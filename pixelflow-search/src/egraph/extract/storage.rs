//! Storage alternatives live only for one extraction. Direct and indirect
//! names denote the same logical call. Only the sampling contract can lower
//! the indirect name to a filtered read, after selection. A filtered value
//! never enters an arithmetic equality, rewrite, or saturation cache.
mod algebra;

use super::{Candidate, EClassId, ENode, Frozen, Pricing, Problem, Work as _, extract_dag_over};
use crate::egraph::{
    CostFunction, CostNode, Declined, EGraph, Vocabulary,
    decision::{Extraction, SearchModel},
};
use crate::runtime::tiles::{Arm, Bake, FrameRead, cache_cost::Inputs, work::Work};
use pixelflow_ir::{ExprArena, ExprData, ExprId, KernelKey, KernelStore, LatticeShape, Term};
use std::collections::{BTreeMap, BTreeSet};

use crate::egraph::CostModel;
use crate::runtime::tiles::invocation::LinkOracle;

pub(crate) struct Prices<'o> {
    pub(crate) base: CostModel,
    pub(crate) calls: BTreeMap<KernelKey, u64>,
    pub(crate) oracle: Option<&'o dyn LinkOracle>,
}
impl CostFunction for Prices<'_> {
    fn trips(&self, header: pixelflow_ir::FoldHeader) -> u64 {
        self.base.trips(header)
    }

    fn extraction(&self) -> &Extraction {
        self.base.extraction()
    }

    fn node_cost(&self, node: CostNode<'_>) -> u64 {
        match node.0 {
            ENode::Ref { key } => {
                if let Some(&price) = self.calls.get(key) {
                    price
                } else {
                    self.base.node_cost_with_oracle(node, self.oracle)
                }
            }
            _ => self.base.node_cost(node),
        }
    }
}

use crate::runtime::interactions::{SCALE, encode};
use crate::runtime::tiles::{Persistent, indices::Projection};
use pixelflow_ir::{Node, OpKind, SideTable, Variance, arena::BufferDecl};

pub(crate) fn ticks(prior: u128) -> i128 {
    i128::try_from(prior)
        .expect("storage cost exceeds i128")
        .checked_mul(SCALE)
        .expect("storage ticks overflow")
}

/// Operation edges are owned by the consumer. Count the body port of
/// a fold per trip and its bounds once. A fold discharges the same bound
/// operations in the prior and in the directed operand matrix.
pub(crate) struct Edges(Option<(SideTable<i128>, SideTable<Variance>)>);
impl Edges {
    pub(crate) fn new(arena: &ExprArena, model: &SearchModel) -> Self {
        let Some(weights) = model.costs.extraction.interactions.as_ref() else {
            return Self(None);
        };
        let scopes = pixelflow_ir::variance::table(arena.dag());
        let mut costs = arena.dag().side_table(0i128);
        for n in arena.dag().iter() {
            // References have no opcode. Their prices are on the ref leaf,
            // just as in wires::charge in both extraction objectives.
            if matches!(n.get(), ExprData::Ref(_) | ExprData::Apply(_)) {
                continue;
            }
            for (port, p) in n.children().enumerate() {
                if matches!(p.get(), ExprData::Ref(_) | ExprData::Apply(_)) {
                    continue;
                }
                let id = encode((p.kind(), n.kind(), port.try_into().expect("invalid port")));
                let uses = match (n.get(), port) {
                    (ExprData::Reduce(h), 0) => i128::from(model.costs.trips(*h)),
                    _ => 1,
                };
                if let Some(&v) = weights.0.get(&id) {
                    costs[n] = costs[n]
                        .checked_add(i128::from(v) * uses)
                        .expect("edge sum overflow");
                }
            }
        }
        pixelflow_ir::operations::visit_fold_bodies(arena, &scopes, |n, h, body| {
            let inner = body
                .iter()
                .try_fold(0i128, |total, &v| total.checked_add(costs[v]))
                .expect("fold edge sum overflow");
            let charge = inner
                .checked_mul(model.costs.trips(h).into())
                .expect("fold edge trips overflow");
            costs[n] = costs[n].checked_add(charge).expect("fold edge overflow");
        });
        Self(Some((costs, scopes)))
    }
    pub(crate) fn on(&self, shape: LatticeShape, n: Node<'_, ExprData>) -> i128 {
        let Some((costs, scopes)) = &self.0 else {
            return 0;
        };
        let scope = scopes[n];
        if scope.depends_on_binder() {
            return 0;
        }
        costs[n]
            .checked_mul(shape.evals(scope).into())
            .expect("wire frequency overflow")
    }
}
/// A whole schedule is priced once, including shared work and one setup
/// per physical producer. Equal scores retain the first implementation.
pub(crate) struct Winner<T> {
    pub(crate) value: T,
    pub(crate) cost: i128,
}
impl<T> Winner<T> {
    pub(crate) fn direct(value: T, cost: i128) -> Self {
        Self { value, cost }
    }
    pub(crate) fn offer(&mut self, value: T, cost: i128) {
        if cost < self.cost {
            *self = Self { value, cost };
        }
    }
}

pub(crate) struct Applications<'a> {
    pub live: &'a [KernelKey],
    pub links: &'a BTreeMap<KernelKey, (ExprArena, ExprId)>,
    pub recipes: &'a BTreeMap<KernelKey, (ExprId, Bake)>,
}

impl Applications<'_> {
    pub(crate) fn select(
        self,
        caller: Term<'_>,
        shape: LatticeShape,
        search: &SearchModel,
    ) -> Result<BTreeSet<KernelKey>, Declined> {
        let Self {
            live,
            links,
            recipes,
        } = self;
        let costs = &search.costs;
        struct Site {
            key: KernelKey,
            body: ExprId,
            read: ExprId,
            setup: i128,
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
            if let Some((read, bake)) = recipes.get(&key) {
                let index = sites.len();
                let producer = match bake.read.buffers() {
                    [plane] => *planes.entry((plane.id, bake.setup)).or_insert(index),
                    _ => index,
                };
                sites.push(Site {
                    key,
                    body: root,
                    read: pool.splice(arena, *read),
                    setup: ticks(search.materialization_cost(Inputs {
                        setup: bake.setup,
                        ..Inputs::default()
                    })),
                    producer,
                });
            } else {
                fixed.push(root);
            }
        }
        if sites.is_empty() {
            return Ok(BTreeSet::new());
        }
        // Price only implementations. The caller still has opaque leaves and
        // pins the operations it already performs outside those leaves.
        fixed.push(pool.splice_term(caller));
        let work = Work::new(&pool, shape, costs);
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
        let wires = Edges::new(&pool, search);
        let cost = |n| {
            let units = work.price(n);
            let price = if original[n] {
                search.direct_residual_cost(units)
            } else {
                search.materialization_cost(Inputs {
                    read: units,
                    ..Inputs::default()
                })
            };
            ticks(price)
                .checked_add(wires.on(shape, n))
                .expect("operand price overflow")
        };
        // Admit the actual caller. The alias names a reference to the same
        // definition. Tag it with this site's recipe only within this extraction.
        // Never admit the interpolation expression as equal to the source.
        let mut graph = EGraph::new();
        let mut names = BTreeMap::new();
        for n in caller.node().descendants() {
            if let ExprData::Ref(k) = n.get() {
                graph.admit_unit(k.key(), n.variance());
                assert!(
                    names.insert(k.key(), k.clone()).is_none(),
                    "duplicate named leaf"
                );
            }
        }
        let root = crate::egraph::insert(caller, &mut graph, Vocabulary::Runtime)?;
        let mut aliases = BTreeMap::new();
        for site in &sites {
            let direct = names[&site.key].clone();
            let mut alias = KernelStore::intern(&direct.kernel().by_ref());
            while names.contains_key(&alias.key()) {
                alias = KernelStore::intern(&alias.kernel().by_ref());
            }
            let scope = graph.as_frozen().ref_variance(site.key);
            graph.admit_unit(alias.key(), scope);
            let a = graph.add(ENode::Ref { key: site.key });
            let b = graph.add(ENode::Ref { key: alias.key() });
            assert_ne!(a, b, "recipe alias collision");
            graph.union(a, b);
            assert_eq!(graph.find(a), graph.find(b), "missing storage alternative");
            assert!(aliases.insert(site.key, alias.key()).is_none());
            assert!(names.insert(alias.key(), alias).is_none());
        }
        graph.rebuild();
        let root = graph.find(root);
        let frozen = Frozen::new(graph.freeze(), root);
        let problem = frozen.problem();
        let mut users = pool.dag().side_table(0usize);
        let mut scratch = pool.dag().scratch();
        for &root in &fixed {
            for n in pool.at(root).descendants_in(&mut scratch) {
                users[n] += 1;
            }
        }
        // Charge each operation once and retain shared producers until the
        // last selected reader leaves. Reprice complete extracted maps because
        // changing two sites can release work neither could release in isolation.
        let score = |selected: &BTreeSet<KernelKey>| {
            let mut seen = pool.dag().side_table(false);
            let mut scratch = pool.dag().scratch();
            let mut charged = vec![false; sites.len()];
            let mut total = 0i128;
            for s in &sites {
                let source = if selected.contains(&s.key) {
                    if !core::mem::replace(&mut charged[s.producer], true) {
                        total = total.checked_add(s.setup).expect("storage setup overflow");
                    }
                    s.read
                } else {
                    s.body
                };
                for n in pool.at(source).descendants_in(&mut scratch) {
                    if users[n] == 0 && !core::mem::replace(&mut seen[n], true) {
                        total = total.checked_add(cost(n)).expect("storage work overflow");
                    }
                }
            }
            total
        };
        let mut winner = Winner::direct(BTreeSet::new(), score(&BTreeSet::new()));
        let baseline = winner.cost;
        // The two marginal prices are measured against fixed demand contexts,
        // never against an earlier site's greedy choice. Both run the ordinary
        // weighted extractor over the very same frozen graph.
        for sampled in [false, true] {
            let mut demand = pool.dag().side_table(0usize);
            let mut readers = vec![0usize; sites.len()];
            for s in &sites {
                let root = if sampled {
                    readers[s.producer] += 1;
                    s.read
                } else {
                    s.body
                };
                for n in pool.at(root).descendants_in(&mut scratch) {
                    demand[n] += 1;
                }
            }
            let mut charges = Prices {
                base: costs.clone(),
                calls: live.iter().map(|&key| (key, 0)).collect(),
                oracle: None,
            };
            for s in &sites {
                let old = if sampled { s.read } else { s.body };
                for n in pool.at(old).descendants_in(&mut scratch) {
                    demand[n] = demand[n].checked_sub(1).expect("missing storage demand");
                }
                let mut extra = |root| {
                    pool.at(root)
                        .descendants_in(&mut scratch)
                        .filter(|&n| users[n] == 0 && demand[n] == 0)
                        .map(cost)
                        .try_fold(0i128, i128::checked_add)
                        .expect("marginal work overflow")
                };
                let body = extra(s.body);
                let setup = if readers[s.producer] == usize::from(sampled) {
                    s.setup
                } else {
                    0
                };
                let read = extra(s.read)
                    .checked_add(setup)
                    .expect("storage read overflow");
                // Equal common work cancels. Preserve sub-row setup differences
                // by using already integrated lattice prices, even for one unit.
                let common = body.min(read);
                let residual = |v: i128| {
                    u64::try_from(v.checked_sub(common).expect("storage delta overflow"))
                        .expect("storage price exceeds u64")
                };
                *charges.calls.get_mut(&s.key).expect("missing direct price") = residual(body);
                assert!(
                    charges
                        .calls
                        .insert(aliases[&s.key], residual(read))
                        .is_none()
                );
                for n in pool.at(old).descendants_in(&mut scratch) {
                    demand[n] += 1;
                }
            }
            let picked = extract_dag_over(
                problem,
                &Pricing {
                    costs: &charges,
                    shape: LatticeShape::POINT,
                },
            );
            let refs: BTreeSet<_> = picked
                .selection
                .picks()
                .filter_map(|(class, node)| {
                    match problem
                        .egraph()
                        .node_for_tag(class, node)
                        .expect("lost placement pick")
                    {
                        ENode::Ref { key } => Some(*key),
                        _ => None,
                    }
                })
                .collect();
            let mut reads = BTreeSet::new();
            for s in &sites {
                let read = refs.contains(&aliases[&s.key]);
                assert_ne!(read, refs.contains(&s.key), "ambiguous storage selection");
                if read {
                    reads.insert(s.key);
                }
            }
            let price = score(&reads);
            if std::env::var_os("PF_PATH_AUDIT").is_some() {
                eprintln!(
                    "STORAGE_DP {} {} {} {} {} {}",
                    shape.extent()[0],
                    shape.extent()[1],
                    sites.len(),
                    usize::from(sampled),
                    reads.len(),
                    price
                );
            }
            winner.offer(reads, price);
        }
        if std::env::var_os("PF_PATH_AUDIT").is_some() {
            eprintln!(
                "STORAGE {} {} {} {} {}",
                sites.len(),
                winner.value.len(),
                baseline,
                winner.cost,
                search.interaction_count()
            );
        }
        Ok(winner.value)
    }
}

// The storage graph speaks in Gather, but the backend must also compute
// floor, bounds and a linear address. Ask the ordinary IR lowering for
// that work. Stop at operands already priced by the shared extractor.
// Keep RawGather on the backend side of the vocabulary boundary.
fn physical_read(read: Term<'_>, shape: LatticeShape, model: &SearchModel) -> u64 {
    let mut a = ExprArena::new();
    let id = a.splice_term(read);
    let root = pixelflow_ir::passes::expand_gather(&mut a, id);
    let load = a.at(root);
    assert_eq!(load.kind(), OpKind::RawGather, "missing physical load");
    let mut visible = a.dag().side_table(false);
    for n in a.at(id).descendants() {
        visible[n] = true;
    }
    let work = Work::new(&a, shape, &model.costs);
    let visits = u128::from(shape.evals(work.scope(load)));
    let address = load.kids()[1]
        .descendants()
        .filter(|&n| !visible[n])
        .try_fold(0u128, |sum, n| sum.checked_add(work.price(n)))
        .expect("coordinate address cost overflow");
    let unit = model.materialization_cost(Inputs {
        read: model.costs.cost(load.kind()) as u128,
        ..Inputs::default()
    });
    let price = unit
        .checked_add(model.direct_residual_cost(address / visits))
        .expect("coordinate read price overflow");
    u64::try_from(price).expect("coordinate read cost exceeds u64")
}

/// Per-frame work and latency of a physical read. Work already includes
/// its frequency and amortized setup. Reapplying the lattice would square
/// the number of reads.
struct Physical<'a> {
    shape: LatticeShape,
    model: &'a SearchModel,
    reads: BTreeMap<KernelKey, (u64, i128, u64)>,
    pinned: BTreeMap<KernelKey, (u64, i128)>,
    // Each buffer is one shared setup. A gather owns only its local read,
    // leaving all its operand work visible to the ordinary DAG extractor.
    tables: BTreeMap<BufferDecl, (u64, i128)>,
    physical_ops: BTreeMap<ENode, u64>,
    // Private to this graph. The exact arm of a guarded projection must
    // never recursively select the projection itself.
    fallback: BTreeMap<KernelKey, u64>,
}
impl<'a> Physical<'a> {
    fn new(model: &'a SearchModel, shape: LatticeShape) -> Self {
        Self {
            shape,
            model,
            reads: BTreeMap::new(),
            pinned: BTreeMap::new(),
            tables: BTreeMap::new(),
            physical_ops: BTreeMap::new(),
            fallback: BTreeMap::new(),
        }
    }

    fn gather(&mut self, node: ENode, source: Term<'_>, read: Term<'_>) {
        let local = self.model.focused("cell", source);
        let unit = physical_read(read, self.shape, &local);
        assert!(
            self.physical_ops.insert(node, unit).is_none(),
            "duplicate physical read price"
        );
    }
}

impl crate::runtime::tiles::FramePrices<'_> {
    // A certified implementation is a single settled expression. Price it
    // with the same physical coefficients as a frame, without creating an
    // equality between implementations with different error certificates.
    pub(crate) fn capture_quote(
        &self,
        graph: &mut EGraph,
        term: Term<'_>,
        tables: &BTreeSet<BufferDecl>,
    ) -> Result<super::Quote, Declined> {
        let model = self.model;
        let shape = LatticeShape::new(self.extent);
        let frames = self.frames;
        let (entry, nodes) = crate::egraph::insert::storage_classes(term, graph)?;
        let mut prices = Physical::new(model, shape);
        for n in term.node().descendants() {
            if !matches!(*n, ExprData::Op(OpKind::Gather | OpKind::Lookup)) {
                continue;
            }
            let ExprData::Buffer(slot) = *n.kids()[0] else {
                continue;
            };
            let decl = *term
                .env()
                .buffers
                .get(usize::from(slot.0))
                .expect("gather without declaration");
            if !tables.contains(&decl) {
                continue;
            }
            prices.tables.entry(decl).or_insert_with(|| {
                let local = model.focused("cell.bake", term.at(n));
                let stores = u128::from(decl.width) * u128::from(decl.height);
                let setup = local.materialization_cost(Inputs {
                    stores,
                    bytes: stores * size_of::<f32>() as u128,
                    planes: 1,
                    ..Inputs::default()
                });
                (
                    u64::try_from(setup.div_ceil(u128::from(frames.get())))
                        .expect("precision table price overflow"),
                    0,
                )
            });
            // The target's Lookup opcode already prices the shuffle.
            // Only a Gather has extra, lane-varying address arithmetic.
            if n.kind() == OpKind::Lookup {
                continue;
            }
            let operands: Vec<_> = n
                .children()
                .map(|c| nodes[c].expect("missing precision read operand"))
                .collect();
            let node = ENode::apply(OpKind::Gather, &operands);
            prices.gather(node, term.at(n), term.at(n));
        }
        Ok(super::quote(
            graph,
            entry,
            &Pricing {
                costs: &prices,
                shape,
            },
        ))
    }
}

impl CostFunction for Physical<'_> {
    fn node_cost(&self, node: CostNode<'_>) -> u64 {
        match node.0 {
            ENode::Ref { key } if self.fallback.contains_key(key) => self.fallback[key],
            ENode::Ref { key } => self.reads[key].2,
            ENode::Buffer(decl) if self.tables.contains_key(decl) => 0,
            ENode::Op { .. } if self.physical_ops.contains_key(node.0) => self.physical_ops[node.0],
            _ => u64::try_from(
                self.model
                    .direct_residual_cost(u128::from(self.model.costs.node_cost(node))),
            )
            .expect("direct physical price exceeds u64"),
        }
    }
    fn retained(&self, node: CostNode<'_>) -> (u64, i128) {
        match node.0 {
            ENode::Ref { key } if self.fallback.contains_key(key) => (0, 0),
            ENode::Ref { key } => self.pinned[key],
            _ => (0, 0),
        }
    }
    fn integrated(&self, node: CostNode<'_>) -> Option<(u64, i128)> {
        match node.0 {
            ENode::Ref { key } if self.fallback.contains_key(key) => None,
            ENode::Ref { key } => {
                let (work, correction, _) = self.reads[key];
                Some((work, correction))
            }
            ENode::Buffer(decl) => self.tables.get(decl).copied(),
            _ => None,
        }
    }
    fn signed_work(&self) -> bool {
        true
    }
    fn integrated_demand(&self) -> bool {
        true
    }
    fn trips(&self, header: pixelflow_ir::FoldHeader) -> u64 {
        self.model.costs.trips(header)
    }
    fn extraction(&self) -> &Extraction {
        self.model.costs.extraction()
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum Storage {
    Plane(ExprId),
    Index(ExprId),
    Cells(ExprId),
    Persistent(ExprId),
    Baked(usize),
    Update(usize),
}

/// The expression and the resources it actually reads are a single result.
/// Opaque slots are resolved at binding. All other reads are already part of
/// the winning DAG, including their selected address and guard expressions.
pub(crate) struct FrameChoice {
    pub source_unchanged: bool,
    pub selected: BTreeSet<Storage>,
    pub rank: u128,
    pub arena: ExprArena,
    pub root: ExprId,
    pub slots: BTreeMap<ExprId, ExprId>,
    pub owners: BTreeMap<ExprId, ExprId>,
    pub changed: BTreeSet<ExprId>,
}

pub(crate) struct LinkedFrame<'a> {
    pub arena: &'a ExprArena,
    pub root: ExprId,
    pub edges: &'a Edges,
}

pub(crate) struct FrameOffers<'a> {
    pub offers: &'a BTreeMap<ExprId, Option<FrameRead>>,
    pub projections: &'a BTreeMap<ExprId, Projection>,
    pub cells: &'a BTreeMap<ExprId, Projection>,
    pub persistent: &'a BTreeMap<ExprId, Projection>,
    // Distinct proofs can offer competing captures at the same source site.
    pub baked: &'a [(ExprId, crate::runtime::tiles::BakedOffer)],
    pub updates: &'a [crate::runtime::tiles::UpdateOffer],
}

#[derive(Default)]
struct Refresh {
    build: Inputs,
    reuse: Inputs,
    edges: i128,
}

impl Refresh {
    fn charge(
        &mut self,
        body: &pixelflow_ir::Kernel,
        model: &SearchModel,
        regions: &[([u32; 2], u32)],
    ) {
        let mut a = ExprArena::new();
        let root = a.splice_term(body.term());
        let work = Work::new(&a, LatticeShape::POINT, &model.costs);
        let edges = Edges::new(&a, model);
        for &(grid, n) in regions {
            if n == 0 || grid.contains(&0) {
                continue;
            }
            let shape = LatticeShape::new(grid);
            for node in a.at(root).descendants() {
                self.build.producer = work
                    .on(shape, node)
                    .checked_mul(u128::from(n))
                    .and_then(|v| self.build.producer.checked_add(v))
                    .expect("coordinate producer work overflow");
                self.edges = edges
                    .on(shape, node)
                    .checked_mul(i128::from(n))
                    .and_then(|v| self.edges.checked_add(v))
                    .expect("coordinate producer edges overflow");
            }
        }
    }
}

impl crate::runtime::tiles::FramePrices<'_> {
    // A guarded read is shared by the test and the value. Refresh only
    // the proved support. Assume every binding changes until a fitted
    // model prices reuse. Static captures are charged once per producer.
    fn update_price(&self, offer: &crate::runtime::tiles::UpdateOffer) -> (u64, i128) {
        let model = self.model.focused("cell.update", offer.producer.term());
        let frames = self.frames.get();
        let horizon = u128::from(frames);
        let mut cost = Refresh::default();
        let mut widths = BTreeMap::<u32, u32>::new();
        for &(x, end) in offer.update.spans.rows() {
            if end > x {
                *widths.entry(end - x).or_default() += 1;
            }
        }
        let regions: Vec<_> = widths.iter().map(|(&w, &n)| ([w, 1], n)).collect();
        cost.charge(&offer.producer, &model, &regions);
        let work = cost.build.producer;
        cost.build.producer = work.checked_mul(horizon).expect("update work overflow");
        cost.build.stores = u128::from(offer.update.spans.samples()) * horizon;
        cost.build.bytes =
            u128::from(offer.decl.width) * u128::from(offer.decl.height) * size_of::<f32>() as u128;
        cost.build.compare_bytes =
            offer.producer.uniforms().len() as u128 * size_of::<f32>() as u128 * horizon;
        cost.build.planes = 1;
        cost.build.programs = 1 + widths.len() as u128;
        let total = model.materialization_cost(cost.build);
        let prior = total.div_ceil(horizon);
        let correction = ticks(prior.checked_mul(horizon).expect("update price overflow") - total);
        let mut edges = cost
            .edges
            .checked_mul(i128::from(model.calls.materialize.producer))
            .and_then(|e| e.checked_sub(correction / i128::from(frames)))
            .expect("update edge price overflow");
        let mut units = u64::try_from(prior).expect("update price exceeds u64");
        for c in &offer.update.captures {
            let (p, e) = self.baked_price(c.decl, &c.producer, c.samples());
            units = units.saturating_add(p);
            edges = edges.checked_add(e).expect("capture edge overflow");
        }
        if std::env::var_os("PF_COORDINATE_TRACE").is_some() {
            eprintln!(
                "UPDATE_PRICE {:?} samples={} captures={} work={work} prior={units}",
                offer.decl.id,
                offer.update.spans.samples(),
                offer.update.captures.len()
            );
        }
        (units, edges)
    }

    // The artifact owns the bytes. Price the offline work independently of
    // runtime producer work. Loading the immutable capture writes every slot,
    // including any padding. A shared Buffer leaf incurs the charge once.
    fn baked_price(
        &self,
        decl: BufferDecl,
        producer: &pixelflow_ir::Kernel,
        samples: u32,
    ) -> (u64, i128) {
        assert!(
            producer.uniforms().is_empty() && producer.buffers().is_empty(),
            "open AOT cell producer"
        );
        let model = self.model.focused("cell.bake", producer.term());
        let slots = u128::from(decl.width) * u128::from(decl.height);
        let mut cost = Refresh::default();
        // The sparse producer is evaluated at individual points. Factor each
        // point's work out of the horizon into the build-time column.
        cost.charge(producer, &model, &[([1, 1], samples)]);
        let inputs = Inputs {
            body_work: cost.build.producer,
            bytes: slots * size_of::<f32>() as u128,
            stores: slots,
            planes: 1,
            programs: 1,
            ..Inputs::default()
        };
        let total = model.materialization_cost(inputs);
        let frames = u128::from(self.frames.get());
        let prior = total.div_ceil(frames);
        let rounding = ticks(prior.checked_mul(frames).expect("AOT price overflow") - total);
        let edges = cost
            .edges
            .checked_mul(i128::from(model.calls.materialize.body_work))
            .and_then(|v| v.checked_sub(rounding))
            .expect("AOT edge price overflow");
        (
            u64::try_from(prior).expect("AOT table price exceeds u64"),
            edges / i128::from(self.frames.get()),
        )
    }

    /// One cold grid. For invariant H, estimate a one-cell shift per moving
    /// axis per later bind. This is an occupancy prior only. The runtime checks
    /// actual labels and captures, using fresh production for every miss.
    /// Distinct windows of one H expose potential sharing in the reuse row.
    /// Unknown overlap is never guaranteed. Equal tables share one buffer leaf.
    fn table_price(
        &self,
        decl: BufferDecl,
        producer: &pixelflow_ir::Kernel,
        retention: Option<(&Persistent, usize)>,
    ) -> (u64, i128) {
        use crate::egraph::decision::Site;
        let model = self.model.focused("cell.producer", producer.term());
        let grid = [decl.width, decl.height];
        let frames = self.frames.get();
        let horizon = u128::from(frames);
        let count = u128::from(decl.width) * u128::from(decl.height);
        let builds = if producer.uniforms().is_empty() {
            1
        } else {
            frames
        };
        let mut cost = Refresh::default();
        cost.build.planes = 1;
        cost.build.bytes = count * size_of::<f32>() as u128;
        cost.build.stores = count * u128::from(builds);
        let mut reuse = 0;
        if let Some((cue, siblings)) = retention {
            let [dx, dy] = cue
                .origins
                .each_ref()
                .map(|v| u32::from(!v.uniforms().is_empty()));
            let key_bytes = 2 * size_of::<i32>() + cue.body.uniforms().len() * size_of::<f32>();
            cost.build.bytes += key_bytes as u128;
            cost.reuse.compare_bytes = key_bytes as u128 * horizon;
            cost.reuse.shared_factors = siblings as u128;
            for origin in &cue.origins {
                cost.charge(origin, &model, &[([1, 1], frames)]);
            }
            if cue.body.uniforms().is_empty() {
                let later = builds - 1;
                let [w, h] = grid;
                let overlap = u128::from(w - dx) * u128::from(h - dy) * u128::from(later);
                cost.reuse.read = overlap;
                // Changed windows copy overlapping samples into the snapshot,
                // so the store count still includes the entire new rectangle.
                cost.charge(
                    producer,
                    &model,
                    &[(grid, 1), ([dx, h], later), ([w - dx, dy], later)],
                );
            } else {
                cost.charge(producer, &model, &[(grid, builds)]);
            }
            reuse = model.evaluator().price(
                Site::Call("reuse"),
                crate::runtime::tiles::cache_cost::COLUMNS,
                cost.reuse.row(),
                model.calls.reuse.row(),
            );
            if std::env::var_os("PF_COORDINATE_TRACE").is_some() {
                eprintln!(
                    "PERSIST_PRICE {:?} {frames} {} {} {} {siblings} {reuse}",
                    decl.id, cost.build.stores, cost.reuse.read, cost.build.producer
                );
            }
        } else {
            cost.charge(producer, &model, &[(grid, builds)]);
        }
        let total = model
            .materialization_cost(cost.build)
            .checked_add(reuse)
            .expect("coordinate retention charge overflow");
        let prior = total.div_ceil(horizon);
        let rounding = ticks(
            prior
                .checked_mul(horizon)
                .expect("coordinate price overflow")
                - total,
        );
        let correction = cost
            .edges
            .checked_sub(rounding)
            .expect("coordinate correction overflow");
        (
            u64::try_from(prior).expect("coordinate table exceeds u64"),
            correction / i128::from(self.frames.get()),
        )
    }
}

/// The same polarity orders the reader, its charges and the exact leaf.
struct BoundGuard {
    mask: ExprId,
    direct: ExprId,
    sample_on: Arm,
}

impl BoundGuard {
    // Swapping is its own inverse. Convert sample/direct to yes/no and back.
    fn order<T>(&self, left: T, right: T) -> [T; 2] {
        match self.sample_on {
            Arm::Then => [left, right],
            Arm::Else => [right, left],
        }
    }

    fn exact_leaf(&self, reader: &mut ENode, exact: EClassId) {
        let [_, yes, no] = reader.children_slice_mut() else {
            panic!("malformed guarded reconstruction");
        };
        let [_, direct] = self.order(yes, no);
        *direct = exact;
    }

    /// Reduce only the private work of the exact arm by the guard estimate.
    /// The mask and taps already participate in shared physical pricing.
    fn exact_price(&self, arena: &ExprArena, model: &SearchModel) -> u64 {
        let mask = arena.at(self.mask);
        let mut required = mask.dag().side_table(false);
        for node in mask.descendants() {
            required[node] = true;
        }
        let cost = arena
            .at(self.direct)
            .descendants()
            .filter(|&node| !required[node])
            .fold(0u64, |total, node| {
                total.saturating_add(model.costs.cost(node.kind()) as u64)
            });
        let [yes, no] = self.order(0, cost);
        u64::try_from(model.materialization_cost(Inputs {
            residual: u128::from(model.costs.extraction().arms(yes, no)),
            ..Inputs::default()
        }))
        .expect("exact arm price overflow")
    }
}

impl FrameRead {
    /// Only the bound site can supply the original expression and its captures.
    fn bind(&self, arena: &mut ExprArena, source: Term<'_>) -> (ExprId, Option<BoundGuard>) {
        let sample = arena.splice_term(self.read.term());
        let Some((mask, sample_on)) = &self.guard else {
            return (sample, None);
        };
        let guard = BoundGuard {
            mask: arena.splice_term(mask.term()),
            direct: arena.splice_term(source),
            sample_on: *sample_on,
        };
        let [yes, no] = guard.order(sample, guard.direct);
        let root = arena.push_ternary(OpKind::If, guard.mask, yes, no);
        (root, Some(guard))
    }
}

/// One physical projection is incident to two shared resources. Other
/// projections at this address reuse the taps' coordinates. Other addresses
/// reading this declaration reuse the table, including its setup.
struct Filtered {
    direct: ENode,
    read: ENode,
    table: BufferDecl,
    address: Vec<[EClassId; 2]>,
}

fn filtered_edits(problem: Problem<'_>, reads: Vec<Filtered>) -> Vec<Vec<Candidate>> {
    if reads.len() < 2 {
        return Vec::new();
    }
    let graph = problem.graph();
    let egraph = problem.egraph();
    let mut views = BTreeMap::new();
    let mut tables = BTreeMap::new();
    let mut members = BTreeMap::new();
    for read in reads {
        let mut address = read.address;
        for tap in &mut address {
            *tap = tap.map(|x| egraph.find(x));
        }
        address.sort_unstable();
        let node = egraph.canonical_node(read.read);
        members.insert(
            node,
            (egraph.canonical_node(read.direct), address, read.table),
        );
    }
    let mut alternatives = Vec::new();
    for live in graph.lives().filter(|&l| graph.candidate(l, 1).is_some()) {
        let node = |c| egraph.node(graph.node_id(c));
        for sample in graph.candidates(live) {
            let Some((source, address, table)) = members.get(node(sample)) else {
                continue;
            };
            let direct = graph
                .candidates(live)
                .find(|&c| node(c) == source)
                .expect("filtered alternative lost its direct source");
            let i = alternatives.len();
            alternatives.push([direct, sample]);
            views.entry(address).or_insert_with(Vec::new).push(i);
            tables.entry(table).or_insert_with(Vec::new).push(i);
        }
    }

    let families = shared_resources(alternatives.len(), views.values().chain(tables.values()));
    let mut edits = Vec::new();
    for family in families {
        for arm in [0, 1] {
            let mut proposal = Vec::new();
            for &i in &family {
                let candidate = alternatives[i][arm];
                if proposal
                    .last()
                    .is_some_and(|prior: &Candidate| prior.live() == candidate.live())
                {
                    // More than one representation for the same class.
                    // Its alternatives still compete singly.
                    proposal.clear();
                    break;
                }
                proposal.push(candidate);
            }
            if proposal.len() > 1 {
                edits.push(proposal);
            }
        }
    }
    edits
}

/// Nominate each individual resource and each connected component of
/// the address/declaration incidence graph. The latter releases the last
/// reader even when two views share only some of their material outputs.
/// A star per resource keeps the total number of edges linear.
fn shared_resources<'a>(
    count: usize,
    groups: impl Iterator<Item = &'a Vec<usize>>,
) -> Vec<Vec<usize>> {
    let mut families = BTreeSet::new();
    let mut adjacent = vec![Vec::new(); count];
    for group in groups.filter(|group| group.len() > 1) {
        families.insert(group.clone());
        for &other in &group[1..] {
            adjacent[group[0]].push(other);
            adjacent[other].push(group[0]);
        }
    }
    let mut seen = vec![false; count];
    for i in 0..count {
        if seen[i] || adjacent[i].is_empty() {
            continue;
        }
        let mut stack = vec![i];
        let mut component = Vec::new();
        while let Some(site) = stack.pop() {
            if !core::mem::replace(&mut seen[site], true) {
                component.push(site);
                stack.extend_from_slice(&adjacent[site]);
            }
        }
        component.sort_unstable();
        families.insert(component);
    }
    let mut families: Vec<_> = families.into_iter().collect();
    families.sort_by_key(|family| core::cmp::Reverse(family.len()));
    families
}

/// One extraction for the whole linked frame. Opaque names denote planes
/// and index recipes. Exact coordinate tables enter as real gathers, only
/// in this domain-scoped graph. No approximate read enters an equality.
pub(crate) fn frame(
    LinkedFrame { arena, root, edges }: LinkedFrame<'_>,
    crate::runtime::tiles::FramePrices {
        extent,
        frames,
        model,
    }: crate::runtime::tiles::FramePrices<'_>,
    FrameOffers {
        offers,
        projections,
        cells,
        persistent,
        baked,
        updates,
    }: FrameOffers<'_>,
) -> Result<FrameChoice, Declined> {
    let shape = LatticeShape::new(extent);
    let mut optimizer = algebra::optimizer(model, shape);
    let mut graph = optimizer.fresh_graph();
    let (entry, classes) = crate::egraph::insert::storage_classes(arena.term(root), &mut graph)?;
    let work = Work::new(arena, shape, &model.costs);
    let mut prices = Physical::new(model, shape);
    // Count the paths crossing the cut. An operand with an outside
    // reader (and everything it depends on) survives this substitution.
    let mut readers = arena.dag().side_table(0usize);
    let mut released = arena.dag().side_table(0usize);
    let mut pending = Vec::new();
    for node in arena.dag().iter() {
        for child in node.children() {
            readers[child] += 1;
        }
    }
    let mut sites = BTreeMap::new();
    let mut scratch = arena.dag().scratch();
    let mut filtered = 0usize;
    let mut sampled = 0usize;
    // Capture the source operator before exact equalities merge its class
    // with an operand. A class representative alone cannot identify a call.
    let source_root = root;
    let mut original = arena.dag().side_table(None);
    for node in arena.dag().iter() {
        if let Some(class) = classes[node] {
            original[node] = Some(*graph.nodes(class).next().expect("empty source class"));
        }
    }
    // Algebra runs only on the exact domain. Physical implementations may
    // consume the proofs, but must never feed equations back into the runner.
    let stats = algebra::explore(&mut optimizer, &mut graph, entry);
    let mut graph = graph.into_graph();
    if stats.unions != 0 {
        graph.reindex_sources(arena.dag().iter().filter_map(|n| classes[n]));
    }
    let mut exact_classes = arena.dag().side_table(None);
    let mut use_count = vec![0usize; graph.num_classes()];
    for node in arena.dag().iter() {
        if let Some(class) = classes[node] {
            let canonical = graph.find(class);
            exact_classes[node] = Some(canonical);
            use_count[canonical.0 as usize] += 1;
        }
    }
    if std::env::var_os("PF_PATH_AUDIT").is_some() {
        let units = arena
            .dag()
            .iter()
            .filter(|&n| {
                classes[n].is_some_and(|class| {
                    !matches!(*n, ExprData::Const(_))
                        && graph.nodes(class).any(|&node| node == ENode::constant(1.))
                })
            })
            .count();
        eprintln!("FRAME_ALGEBRA_ONES {units}");
    }
    let mut fallback = BTreeMap::new();
    let mut blended = Vec::new();
    let mut taps = Vec::new();
    let source_count = graph.num_classes();
    let spatial = offers.iter().map(|(&id, b)| (id, b.as_ref(), None));
    let indexed = projections.iter().map(|(&id, p)| (id, None, Some(p)));
    for (id, recipe, projection) in spatial.chain(indexed) {
        let n = arena.at(id);
        let scope = match (projection, recipe) {
            (Some(_), _) => "index",
            (_, Some(_)) => "filtered",
            _ => "plane",
        };
        let local = model.focused(scope, arena.term(id));
        let model = local.as_ref();
        let class = classes[n].expect("a storage site has no source class");
        // A filtered read is authorized for its own original consumers. Do
        // not transfer that permission to other expressions proved equal.
        if recipe.is_some() && use_count[exact_classes[n].expect("filtered class").0 as usize] > 1 {
            continue;
        }
        let scope = work.scope(n);
        let visits = u128::from(shape.evals(scope));
        let (prior, correction) = if let Some(p) = projection {
            p.price(shape, model)
        } else if let Some(bake) = recipe {
            filtered += 1;
            let mut a = ExprArena::new();
            let (r, guard) = bake.bind(&mut a, arena.term(id));
            if let Some(decl) = bake.table {
                // Reconstruction is authorized only in the physical phase.
                // Keep the real read DAG so both the warp and the interpolation
                // weights can be shared by several fields. No arithmetic rules
                // run here and no equation escapes into saturation.
                let (result, nodes) =
                    crate::egraph::insert::storage_classes(a.term(r), &mut graph)?;
                let make = |node: Node<'_, ExprData>| {
                    let args: Vec<_> = node
                        .children()
                        .map(|c| nodes[c].expect("missing filtered operand"))
                        .collect();
                    ENode::apply(node.kind(), &args)
                };
                let setup = model.materialization_cost(Inputs {
                    setup: bake.setup,
                    ..Inputs::default()
                });
                let setup = u64::try_from(setup).expect("filtered setup exceeds u64");
                let slot = prices.tables.entry(decl).or_insert((setup, 0));
                slot.0 = slot.0.max(setup);
                let mut address = Vec::new();
                let mut reader = make(a.at(r));
                let mut entry = result;
                if let Some(g) = guard {
                    let key = a.term(r).key();
                    assert!(
                        fallback.insert(key, id).is_none(),
                        "ambiguous guarded direct arm"
                    );
                    let price = g.exact_price(&a, model);
                    assert!(
                        prices.fallback.insert(key, price).is_none(),
                        "duplicate exact arm"
                    );
                    graph.admit_unit(key, scope);
                    let exact = graph.add(ENode::Ref { key });
                    g.exact_leaf(&mut reader, exact);
                    entry = graph.add(reader);
                    if std::env::var_os("PF_PATH_AUDIT").is_some() {
                        eprintln!("BODY_GUARD {id:?} {:?} {price}", decl.id);
                    }
                }
                for n in a.at(r).descendants() {
                    if matches!(*n, ExprData::Op(OpKind::Gather))
                        && let ExprData::Buffer(slot) = *n.kids()[0]
                        && a.buffers()[usize::from(slot.0)] == decl
                    {
                        address.push(
                            [n.kids()[1], n.kids()[2]]
                                .map(|c| nodes[c].expect("missing tap address")),
                        );
                    }
                    if let ExprData::Op(op) = *n
                        && let Some(class) = nodes[n]
                        && class.0 as usize >= source_count
                    {
                        let cost = model.materialization_cost(Inputs {
                            read: model.costs.cost(op) as u128,
                            ..Inputs::default()
                        });
                        taps.push((
                            if n == a.at(r) { reader } else { make(n) },
                            u64::try_from(cost).expect("filtered read price overflow"),
                        ));
                    }
                }
                assert!(!address.is_empty(), "filtered projection lacks a gather");
                blended.push((
                    Filtered {
                        direct: original[n].expect("missing original operator"),
                        read: reader,
                        table: decl,
                        address,
                    },
                    id,
                ));
                graph.union(class, entry);
                assert_eq!(
                    graph.find(class),
                    graph.find(entry),
                    "filtered alternative refused"
                );
                continue;
            }
            let read = Work::new(&a, shape, &model.costs);
            let wires = Edges::new(&a, model);
            let (units, adjustment) = a
                .at(r)
                .descendants()
                .try_fold((0u128, 0i128), |(p, d), node| {
                    Some((
                        p.checked_add(read.price(node))?,
                        d.checked_add(wires.on(shape, node))?,
                    ))
                })
                .expect("filtered read price overflow");
            (
                model.materialization_cost(Inputs {
                    setup: bake.setup,
                    read: units,
                    ..Inputs::default()
                }),
                adjustment,
            )
        } else {
            let grid = scope.project_coordinates(extent, 1);
            let small = LatticeShape::new(grid);
            let stores = u128::from(grid[0]) * u128::from(grid[1]);
            let (producer, adjustment) = n
                .descendants_in(&mut scratch)
                .try_fold((0u128, 0i128), |(p, d), child| {
                    Some((
                        p.checked_add(work.on(small, child))?,
                        d.checked_add(edges.on(small, child))?,
                    ))
                })
                .expect("projected producer price overflow");
            let mut inputs = Inputs {
                producer,
                stores,
                planes: 1,
                bytes: stores * 4,
                ..Inputs::default()
            };
            inputs.add_reads(scope, visits * u128::from(frames.get()));
            let total = model.materialization_cost(inputs);
            let horizon = u128::from(frames.get());
            let base = total.div_ceil(horizon);
            let rounding = ticks(base * horizon - total);
            (
                base,
                adjustment
                    .checked_sub(rounding)
                    .expect("storage correction overflow")
                    / i128::from(frames.get()),
            )
        };
        let integrated = u64::try_from(prior).expect("frame cost exceeds u64");
        let local = u64::try_from(prior.div_ceil(visits)).expect("local latency exceeds u64");
        // Canonical includes binding identities. This graph is local to
        // extraction and never resolves a scheduled name via KernelStore.
        let (key, choice) = match projection {
            Some(p) => {
                // Different source folds can specialize to one residual.
                // Give each site its own opaque choice while retaining
                // shared buffer identities in the actual lowering recipe.
                let mut name = p.residual.clone();
                while sites.contains_key(&name.term().key()) {
                    name = name.by_ref();
                }
                (name.term().key(), Storage::Index(id))
            }
            None => (arena.term(id).key(), Storage::Plane(id)),
        };
        // A plane replaces its entire subgraph. An index offer already
        // prices the residual loop and its reachable invariant operands.
        // Charging pinned operands again would penalize shared geometry.
        if projection.is_none() {
            pending.push(n);
        }
        while let Some(parent) = pending.pop() {
            for child in parent.children() {
                released[child] += 1;
                if released[child] == readers[child] {
                    pending.push(child);
                }
            }
        }
        let mut held = 0u128;
        let mut adjustment = 0i128;
        for child in n.descendants_in(&mut scratch) {
            if projection.is_none() && child != n && released[child] < readers[child] {
                held = held
                    .checked_add(work.price(child))
                    .expect("pinned work overflow");
                adjustment = adjustment
                    .checked_add(edges.on(shape, child))
                    .expect("pinned edge overflow");
            }
            released[child] = 0;
        }
        let held = model.direct_residual_cost(held);
        assert!(
            prices
                .pinned
                .insert(
                    key,
                    (
                        held.try_into().expect("pinned work exceeds u64"),
                        adjustment
                    )
                )
                .is_none()
        );
        assert!(
            sites.insert(key, choice).is_none(),
            "distinct storage sites share a key"
        );
        assert!(
            prices
                .reads
                .insert(key, (integrated, correction, local))
                .is_none()
        );
        graph.admit_unit(key, scope);
        let alias = graph.add(ENode::Ref { key });
        graph.union(class, alias);
        assert_eq!(
            graph.find(class),
            graph.find(alias),
            "unadmitted frame alternative"
        );
    }
    // No second search, and no persistent equation. The cut proof covers
    // only this linked frame's origin, extent, bindings and address domain.
    // A repeated table is one Buffer leaf even with different address maps.
    let mut families = BTreeMap::<KernelKey, BTreeSet<BufferDecl>>::new();
    for p in persistent.values() {
        let cue = p
            .persistent
            .as_ref()
            .expect("missing persistent coordinate program");
        families
            .entry(cue.body.term().key())
            .or_default()
            .insert(p.producers[0].0);
    }
    let fresh = cells
        .iter()
        .map(|(&id, p)| (id, Storage::Cells(id), p, None));
    let retained = persistent.iter().map(|(&id, p)| {
        let cue = p
            .persistent
            .as_ref()
            .expect("missing persistent coordinate program");
        let others = families[&cue.body.term().key()].len() - 1;
        (id, Storage::Persistent(id), p, Some((cue, others)))
    });
    let captures = baked
        .iter()
        .enumerate()
        .map(|(slot, (id, b))| (*id, Storage::Baked(slot), &b.projection, None));
    let mut pending_cells = Vec::with_capacity(cells.len() + persistent.len() + baked.len());
    for (id, choice, p, retention) in fresh.chain(retained).chain(captures) {
        let [(decl, producer)] = p.producers.as_slice() else {
            panic!("a coordinate cut requires a single table");
        };
        assert_eq!(
            p.residual.buffers(),
            &[*decl],
            "coordinate reader table differs from producer"
        );
        // A physical buffer stores f32 lanes. Price the gather itself
        // and keep any word/mask decoding inside the typed alternative.
        let root = p.residual.root();
        let gather = match root.kind() {
            OpKind::Bits | OpKind::Gt => root.kids()[0],
            _ => root,
        };
        assert_eq!(gather.kind(), OpKind::Gather, "missing coordinate read");
        let class = classes[arena.at(id)].expect("unreachable coordinate offer");
        let (read, nodes) = crate::egraph::insert::storage_classes(p.residual.term(), &mut graph)?;
        let operands: Vec<_> = gather
            .children()
            .map(|child| nodes[child].expect("missing coordinate operand"))
            .collect();
        let node = ENode::apply(OpKind::Gather, &operands);
        prices.tables.entry(*decl).or_insert_with(|| {
            let prices = crate::runtime::tiles::FramePrices {
                extent,
                frames,
                model,
            };
            if let Storage::Baked(slot) = choice {
                prices.baked_price(*decl, producer, baked[slot].1.samples())
            } else {
                prices.table_price(*decl, producer, retention)
            }
        });
        graph.union(class, read);
        assert_eq!(
            graph.find(class),
            graph.find(read),
            "coordinate offer refused"
        );
        pending_cells.push((id, node, choice, p.residual.term().at(gather)));
    }
    // A single implication proves the *whole* branch. Neither the guarded
    // value nor its sentinel is globally interchangeable with the original
    // scalar. Register the alternative at If and identify it by its private
    // Gather, so no mixed selection can observe the sentinel.
    for (slot, offer) in updates.iter().enumerate() {
        let class = classes[arena.at(offer.site)].expect("unreachable guarded offer");
        let (result, nodes) =
            crate::egraph::insert::storage_classes(offer.residual.term(), &mut graph)?;
        let branch = offer.residual.root();
        assert_eq!(branch.kind(), OpKind::If);
        let test = branch.kids()[0];
        assert_eq!(test.kind(), OpKind::Gt);
        let gather = test.kids()[0];
        assert_eq!(gather.kind(), OpKind::Gather);
        let operands: Vec<_> = gather
            .children()
            .map(|c| nodes[c].expect("missing guarded read operand"))
            .collect();
        let node = ENode::apply(OpKind::Gather, &operands);
        let price = crate::runtime::tiles::FramePrices {
            extent,
            frames,
            model,
        }
        .update_price(offer);
        assert!(
            prices.tables.insert(offer.decl, price).is_none(),
            "duplicate update table"
        );
        graph.union(class, result);
        assert_eq!(
            graph.find(class),
            graph.find(result),
            "guarded alternative refused"
        );
        pending_cells.push((
            offer.site,
            node,
            Storage::Update(slot),
            offer.residual.term().at(gather),
        ));
    }
    graph.rebuild();
    let mut blend_sites = BTreeMap::<ENode, Vec<ExprId>>::new();
    for (read, id) in &blended {
        blend_sites
            .entry(graph.as_frozen().canonical_node(read.read))
            .or_default()
            .push(*id);
    }
    for (node, price) in taps {
        let node = graph.as_frozen().canonical_node(node);
        let unit = prices.physical_ops.entry(node).or_insert(price);
        *unit = (*unit).max(price);
    }
    let mut cell_sites = BTreeMap::<ENode, Vec<Storage>>::new();
    for (id, node, choice, gather) in pending_cells {
        let node = graph.as_frozen().canonical_node(node);
        let sites = cell_sites.entry(node).or_default();
        if sites.is_empty() {
            prices.gather(node, arena.term(id), gather);
        }
        sites.push(choice);
    }
    let root = graph.find(entry);
    let frozen = Frozen::new(graph.freeze(), root);
    let edits = filtered_edits(
        frozen.problem(),
        blended.into_iter().map(|(r, _)| r).collect(),
    );
    if !edits.is_empty() && std::env::var_os("PF_PATH_AUDIT").is_some() {
        eprintln!(
            "STORAGE_PRODUCTS {} {}",
            edits.len(),
            edits.iter().map(Vec::len).max().expect("product")
        );
    }
    let problem = frozen.problem().with_edits(&edits);
    let picked = extract_dag_over(
        problem,
        &Pricing {
            costs: &prices,
            shape,
        },
    );
    let mut chosen = BTreeSet::new();
    for (class, tag) in picked.selection.picks() {
        let node = problem
            .egraph()
            .node_for_tag(class, tag)
            .expect("missing frame selection");
        if let ENode::Ref { key } = node {
            if prices.fallback.contains_key(key) {
                assert!(!sites.contains_key(key), "ambiguous exact arm");
                continue;
            }
            let id = sites[key];
            if let Storage::Plane(site) = id {
                sampled += usize::from(offers[&site].is_some());
            }
            assert!(chosen.insert(id), "duplicated storage selection");
        } else if let Some(ids) = blend_sites.get(node) {
            for &id in ids {
                assert!(
                    chosen.insert(Storage::Plane(id)),
                    "duplicated filtered selection"
                );
                sampled += 1;
                if std::env::var_os("PF_PATH_AUDIT").is_some() {
                    eprintln!("WARP_WIN {id:?}");
                }
            }
        } else if let Some(ids) = cell_sites.get(node) {
            for &choice in ids {
                assert!(chosen.insert(choice), "duplicated coordinate selection");
            }
        }
    }
    let score = picked
        .signed
        .expect("physical selection requires a signed price")
        .rank(picked.dag_cost as u128);
    if std::env::var_os("PF_PATH_AUDIT").is_some() {
        eprintln!(
            "STORAGE_INDEX {} {}",
            projections.len(),
            chosen
                .iter()
                .filter(|s| matches!(s, Storage::Index(_)))
                .count()
        );
        eprintln!(
            "STORAGE_FRAME {} {} {} {} {} {} {}",
            arena.len(),
            sites.len()
                + blend_sites.values().map(Vec::len).sum::<usize>()
                + cells.len()
                + persistent.len()
                + baked.len()
                + updates.len()
                - filtered,
            filtered,
            chosen.len() - sampled,
            sampled,
            picked.dag_cost,
            model.interaction_count()
        );
    }
    // Only recipe leaves are opaque. Replaying the source plus storage IDs
    // would erase the algebraic winner and changes inside a physical reader.
    let mut result = arena.clone();
    let mut slots = BTreeMap::new();
    let frozen = problem.egraph();
    let ids = picked.selection.write_into(frozen, &mut result, |_, key| {
        if let Some(&direct) = fallback.get(&key) {
            return direct;
        }
        let id = match sites[&key] {
            Storage::Plane(id) | Storage::Index(id) => id,
            _ => unreachable!("a concrete table has no opaque reference"),
        };
        assert!(
            slots.insert(id, id).is_none(),
            "duplicate selected reference"
        );
        id
    });
    let winner = *ids.last().expect("frame has no root");
    let source_unchanged = winner == source_root;
    let (live, root, remap) = result.compact_tracked(winner);
    for id in slots.values_mut() {
        *id = remap[result.at(*id)].expect("unreachable opaque leaf");
    }
    let mut selected = BTreeMap::new();
    for ((class, tag), id) in picked.selection.picks().zip(ids) {
        let node = frozen
            .node_for_tag(class, tag)
            .expect("missing chosen node");
        assert!(
            selected
                .insert(frozen.find(class), (frozen.canonical_node(*node), id))
                .is_none(),
            "multiple choices for one frame class"
        );
    }
    let mut owners = BTreeMap::new();
    let mut changed = BTreeSet::new();
    for node in arena.dag().iter() {
        let Some(class) = classes[node] else { continue };
        let Some(&(member, id)) = selected.get(&frozen.find(class)) else {
            continue;
        };
        if member != frozen.canonical_node(original[node].expect("missing source member")) {
            continue;
        }
        let live_id = remap[result.at(id)].expect("unreachable selected expression");
        owners.insert(arena.id_of(node), live_id);
        if id != arena.id_of(node) {
            changed.insert(live_id);
        }
    }
    if std::env::var_os("PF_PATH_AUDIT").is_some() {
        eprintln!(
            "FRAME_SELECTION source={} winner={} opaque={} rebound={} owners={}",
            arena.len(),
            live.len(),
            slots.len(),
            changed.len(),
            owners.len()
        );
    }
    Ok(FrameChoice {
        source_unchanged,
        selected: chosen,
        rank: score,
        arena: live,
        root,
        slots,
        owners,
        changed,
    })
}
#[cfg(test)]
mod coordinate_storage_tests {
    use super::*;
    use crate::runtime::tiles::FramePrices;
    use pixelflow_ir::{Kernel, arena::BufferIdentity};

    #[test]
    fn price_the_lowered_address_without_charging_its_input_twice() {
        let mut a = ExprArena::new();
        let buf = a.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 190,
            height: 1,
        });
        let x = a.push_var(0);
        let y = a.push_var(1);
        let step = a.push_const(2.);
        let key = a.push_ternary(OpKind::MulAdd, y, step, x);
        let zero = a.push_const(0.);
        let g = a.push_gather(buf, key, zero);
        let shape = LatticeShape::new([64, 64]);
        let mut m = SearchModel::default();
        let price = |model: &SearchModel| physical_read(a.term(g), shape, model);
        let base = price(&m);
        m.costs.set_cost(OpKind::MulAdd, 1000);
        assert_eq!(price(&m), base, "the key belongs to the shared DAG");
        let floor = m.costs.cost(OpKind::Floor);
        m.costs.set_cost(OpKind::Floor, floor + 7);
        assert_eq!(price(&m), base + 7, "one varying floor per sample");
        let load = m.costs.cost(OpKind::RawGather);
        m.costs.set_cost(OpKind::RawGather, load + 11);
        assert_eq!(price(&m), base + 18, "one physical load per sample");
    }

    /// A stored read whose floor and load each cost 2³¹ is priced past 2³²,
    /// exactly. Each op's price fits a 32-bit pointer and their sum does not,
    /// so the price is held in 64 bits whatever the target's pointer is.
    /// The `u64` annotations are the check a 64-bit host can make: a price
    /// narrowed to `usize` again does not compile here.
    #[test]
    fn a_stored_reads_price_past_two_to_the_32_is_exact() {
        const HALF: usize = 1 << 31;
        let mut a = ExprArena::new();
        let buf = a.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 190,
            height: 1,
        });
        let x = a.push_var(0);
        let zero = a.push_const(0.);
        let g = a.push_gather(buf, x, zero);
        let shape = LatticeShape::new([64, 64]);
        let mut m = SearchModel::default();
        let base: u64 = physical_read(a.term(g), shape, &m);
        for op in [OpKind::Floor, OpKind::RawGather] {
            let price = m.costs.cost(op);
            m.costs.set_cost(op, price + HALF);
        }
        let dear: u64 = physical_read(a.term(g), shape, &m);
        assert_eq!(dear, base + (1 << 32));
        assert!(dear > u64::from(u32::MAX));
    }

    /// Two consumers use different axes of the same 8-entry function.
    /// The table setup must be paid once while both gathers remain live.
    #[test]
    fn coordinate_maps_pay_shared_bytes_once() {
        let decl = BufferDecl {
            id: BufferIdentity::mint(),
            width: 8,
            height: 1,
        };
        let function = |u: Kernel| u.sin().sin().sin();
        let producer = function(Kernel::x());
        let mut arena = ExprArena::new();
        let mut cells = BTreeMap::new();
        let [x, y] = [Kernel::x(), Kernel::y()].map(|axis| {
            let q = axis.mul(&Kernel::constant(0.125)).floor();
            let id = arena.splice_term(function(q.clone()).term());
            let mut read = ExprArena::new();
            let slot = read.declare_buffer(decl);
            let i = read.splice_term(q.term());
            let z = read.push_const(0.);
            let root = read.push_gather(slot, i, z);
            assert!(
                cells
                    .insert(
                        id,
                        Projection {
                            residual: Kernel::from_parts(read, root),
                            producers: vec![(decl, producer.clone())],
                            persistent: None,
                        }
                    )
                    .is_none()
            );
            id
        });
        let root = arena.push_binary(OpKind::Add, x, y);
        let rank = |bytes| {
            let model = SearchModel::default()
                .reweighted([(("calls.materialize", "bytes"), bytes)])
                .unwrap();
            let FrameChoice {
                selected,
                rank: score,
                ..
            } = frame(
                LinkedFrame {
                    arena: &arena,
                    root,
                    edges: &Edges::new(&arena, &model),
                },
                FramePrices {
                    extent: [64, 64],
                    frames: core::num::NonZeroU32::MIN,
                    model: &model,
                },
                FrameOffers {
                    offers: &BTreeMap::new(),
                    projections: &BTreeMap::new(),
                    cells: &cells,
                    persistent: &BTreeMap::new(),
                    baked: &[],
                    updates: &[],
                },
            )
            .unwrap();
            assert_eq!(
                selected,
                BTreeSet::from([Storage::Cells(x), Storage::Cells(y)])
            );
            score
        };
        assert_eq!(rank(2) - rank(1), u128::try_from(ticks(8 * 4)).unwrap());
    }

    #[test]
    fn overlapping_materials_reach_the_last_reader_without_crossing_independent_views() {
        let groups = [vec![0, 1], vec![1, 2], vec![2, 3], vec![4, 5]];
        assert_eq!(
            shared_resources(7, groups.iter()),
            [
                vec![0, 1, 2, 3],
                vec![0, 1],
                vec![1, 2],
                vec![2, 3],
                vec![4, 5]
            ]
        );
    }

    #[test]
    fn one_witness_chooses_a_read_and_folds_both_its_address_and_its_consumer() {
        let mut arena = ExprArena::new();
        let address = Kernel::x().mul(&Kernel::constant(1.)).add(&Kernel::y());
        let field = address.sin();
        let site = arena.splice_term(field.term());
        let weight = Kernel::x().cos().mul(&Kernel::constant(0.));
        let root = arena.splice_term(field.abs().add(&weight).term());
        let mut read = ExprArena::new();
        let buf = read.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 128,
            height: 1,
        });
        let c = read.splice_term(address.term());
        let i = read.push_unary(OpKind::Floor, c);
        let one = read.push_const(1.);
        let zero = read.push_const(0.);
        let j = read.push_binary(OpKind::Add, i, one);
        let a = read.push_gather(buf, i, zero);
        let b = read.push_gather(buf, j, zero);
        let t = read.push_binary(OpKind::Sub, c, i);
        let delta = read.push_binary(OpKind::Sub, b, a);
        // A fused blend is still a sampled plane. Pricing must not depend on Add.
        let r = read.push_ternary(OpKind::MulAdd, t, delta, a);
        let table = read.buffers()[0];
        let recipe = FrameRead::plane(table, Kernel::from_parts(read, r), 1).unwrap();
        let offers = BTreeMap::from([(site, Some(recipe))]);

        for (price, cached) in [(1, true), (1_000_000, false)] {
            let mut model = SearchModel::default()
                .reweighted([(("calls.materialize", "read"), price)])
                .expect("registered read price");
            model.costs.set_cost(OpKind::Sin, 10_000);
            let outcome = frame(
                LinkedFrame {
                    arena: &arena,
                    root,
                    edges: &Edges::new(&arena, &model),
                },
                FramePrices {
                    extent: [64, 64],
                    frames: core::num::NonZeroU32::MIN,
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
            .expect("legal frame");
            assert_eq!(outcome.selected.contains(&Storage::Plane(site)), cached);
            assert!(outcome.slots.is_empty(), "concrete taps cannot be opaque");
            let result = outcome.arena.at(outcome.root);
            assert_eq!(result.kind(), OpKind::Abs);
            let count = |op| result.descendants().filter(|n| n.kind() == op).count();
            assert_eq!(count(OpKind::Cos), 0);
            assert_eq!(count(OpKind::Sin), usize::from(!cached));
            assert_eq!(count(OpKind::Gather), if cached { 2 } else { 0 });
            // The fused blend remains only on the sampled path. X * 1 never survives.
            assert_eq!(count(OpKind::MulAdd), usize::from(cached));
            assert_eq!(count(OpKind::Mul), 0);
        }
    }

    #[test]
    fn reversed_guards_keep_the_same_demand_exact_arm_and_eligibility() {
        use crate::runtime::tiles::Gate;
        use pixelflow_ir::Uniform;
        let clock = Uniform::new(0.);
        let shift = clock.kernel();
        let row = Kernel::y().sub(&shift);
        let direct = Kernel::x().atan2(&row).sin();
        let mut arena = ExprArena::new();
        let root = arena.splice_term(direct.term());
        let decl = BufferDecl {
            id: BufferIdentity::mint(),
            width: 64,
            height: 64,
        };
        let mut a = ExprArena::new();
        let buffer = a.declare_buffer(decl);
        let x = a.push_var(0);
        let y = a.splice_term(row.term());
        let tap = a.push_gather(buffer, x, y);
        let sample = Kernel::from_parts(a, tap);
        let compare = |mask: Kernel, side: Arm, model: &SearchModel| {
            let read = FrameRead::plane(decl, sample.clone(), 1)
                .expect("declared sample")
                .guarded(mask, side);
            frame(
                LinkedFrame {
                    arena: &arena,
                    root,
                    edges: &Edges::new(&arena, model),
                },
                FramePrices {
                    extent: [64, 64],
                    frames: core::num::NonZeroU32::MIN,
                    model,
                },
                FrameOffers {
                    offers: &BTreeMap::from([(root, Some(read))]),
                    projections: &BTreeMap::new(),
                    cells: &BTreeMap::new(),
                    persistent: &BTreeMap::new(),
                    baked: &[],
                    updates: &[],
                },
            )
            .expect("guarded frame")
        };
        for (price, cached) in [(1, true), (1_000_000, false)] {
            let mut model = SearchModel::default()
                .reweighted([(("calls.materialize", "read"), price)])
                .expect("registered read price");
            model.costs.set_cost(OpKind::Sin, 10_000);
            model.costs.set_cost(OpKind::Gt, 1);
            model.costs.set_cost(OpKind::Le, 1);
            let zero = Kernel::constant(0.);
            let normal = compare(shift.gt(&zero), Arm::Then, &model);
            let reversed = compare(shift.le(&zero), Arm::Else, &model);
            assert_eq!(normal.rank, reversed.rank);
            for (choice, side) in [(normal, Arm::Then), (reversed, Arm::Else)] {
                assert_eq!(choice.selected.contains(&Storage::Plane(root)), cached);
                assert!(choice.slots.is_empty());
                let term = choice.arena.term(choice.root);
                if !cached {
                    assert_eq!(term.canonical(), direct.term().canonical());
                    continue;
                }
                assert_eq!(term.node().kind(), OpKind::If);
                let [mask, yes, no] = *term.node().kids() else {
                    panic!("guard arity")
                };
                let (sampled, exact) = match side {
                    Arm::Then => (yes, no),
                    Arm::Else => (no, yes),
                };
                assert_eq!(term.at(sampled).canonical(), sample.term().canonical());
                assert_eq!(term.at(exact).canonical(), direct.term().canonical());
                let gate =
                    Gate::project(term.at(mask), side, &[clock.decl()]).expect("sample demand");
                for time in [-1., 0., 1.] {
                    assert_eq!(gate.admits(&[time]), time > 0.);
                }
            }
        }
    }

    enum SharedResource {
        Plane,
        Producer,
    }

    /// Compare two mapped uses of a shared plane, or two projections that
    /// share a direct producer. These have opposite coordinated improvements.
    fn filtered_pair(shared: SharedResource, setup: u128, enabled: [bool; 2]) -> FrameChoice {
        let declaration = || BufferDecl {
            id: BufferIdentity::mint(),
            width: 128,
            height: 1,
        };
        let first = declaration();
        let mut arena = ExprArena::new();
        let mut offers = BTreeMap::new();
        let x = Kernel::x();
        let y = Kernel::y();
        let q = x.add(&y);
        let sites = match shared {
            SharedResource::Plane => {
                let other = x.mul(&y).mul(&Kernel::constant(0.025));
                [(q.sin(), q, first), (other.sin(), other, first)]
            }
            SharedResource::Producer => [
                (q.sin().cos(), q.clone(), first),
                (q.sin().abs(), q, declaration()),
            ],
        };
        let mut roots = Vec::new();
        for ((body, address, decl), offer) in sites.into_iter().zip(enabled) {
            let id = arena.splice_term(body.term());
            roots.push(id);
            if !offer {
                continue;
            }
            let mut read = ExprArena::new();
            let slot = read.declare_buffer(decl);
            let c = read.splice_term(address.term());
            let i = read.push_unary(OpKind::Floor, c);
            let one = read.push_const(1.);
            let zero = read.push_const(0.);
            let j = read.push_binary(OpKind::Add, i, one);
            let a = read.push_gather(slot, i, zero);
            let b = read.push_gather(slot, j, zero);
            let t = read.push_binary(OpKind::Sub, c, i);
            let delta = read.push_binary(OpKind::Sub, b, a);
            // Both spellings must keep the same backing resource live.
            let r = if roots.len() == 1 {
                let offset = read.push_binary(OpKind::Mul, t, delta);
                read.push_binary(OpKind::Add, a, offset)
            } else {
                read.push_ternary(OpKind::MulAdd, t, delta, a)
            };
            assert!(
                offers
                    .insert(
                        id,
                        FrameRead::plane(decl, Kernel::from_parts(read, r), setup * 64 * 64)
                    )
                    .is_none()
            );
        }
        let root = arena.push_binary(OpKind::Add, roots[0], roots[1]);
        let mut model = SearchModel::default();
        for op in [
            OpKind::MulAdd,
            OpKind::Mul,
            OpKind::Add,
            OpKind::Sub,
            OpKind::Floor,
            OpKind::Gather,
            OpKind::Cos,
            OpKind::Abs,
        ] {
            model.costs.set_cost(op, 1);
        }
        model.costs.set_cost(OpKind::Sin, 100);
        let result = frame(
            LinkedFrame {
                arena: &arena,
                root,
                edges: &Edges::new(&arena, &model),
            },
            FramePrices {
                extent: [64, 64],
                frames: core::num::NonZeroU32::MIN,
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
        .expect("filtered choices");
        assert!(
            result.slots.is_empty(),
            "plane readers must expose their taps"
        );
        if result.selected.len() == 2 && matches!(shared, SharedResource::Plane) {
            let nodes = || result.arena.at(result.root).descendants();
            assert_eq!(nodes().filter(|n| n.kind() == OpKind::Gather).count(), 4);
            assert_eq!(nodes().filter(|n| n.kind() == OpKind::MulAdd).count(), 1);
            assert_eq!(result.arena.buffers(), &[first]);
        }
        result
    }

    #[test]
    fn two_warps_share_one_filtered_setup_only_when_both_switch() {
        // 150 is more than one direct evaluation (100), less than two.
        for one in [[true, false], [false, true]] {
            assert!(
                filtered_pair(SharedResource::Plane, 150, one)
                    .selected
                    .is_empty()
            );
        }
        let both = |price| filtered_pair(SharedResource::Plane, price, [true; 2]);
        let [a, b] = [150, 151].map(both);
        assert_eq!(a.selected.len(), 2);
        assert_eq!(b.selected.len(), 2);
        assert_eq!(b.rank - a.rank, 64 * 64 * SCALE as u128, "one plane setup");
        assert!(both(250).selected.is_empty());
    }

    #[test]
    fn material_outputs_can_recover_their_shared_direct_producer() {
        // A single setup of 70 beats the shared sine, but two setups
        // cost more than recomputing the sine once for both outputs.
        let both = |price| filtered_pair(SharedResource::Producer, price, [true; 2]);
        assert!(both(70).selected.is_empty());
        assert_eq!(both(20).selected.len(), 2);
    }
}
