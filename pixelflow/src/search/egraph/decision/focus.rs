//! A caller lends only the decision's local subgraph. Positions are
//! ordered operand paths. Absence denotes a missing operand, never zero.
use super::{Evaluator, SearchModel, Site};
use crate::ir::{ExprData, Lit, Term};
use crate::search::egraph::{EClassId, ENode, FrozenGraph};
use std::{borrow::Cow, sync::Arc};

/// Ordered path to one local opcode or leaf.
pub type Probe<'a> = dyn Fn(&[u16]) -> Option<u64> + 'a;
/// Sparse edits to existing named coefficient rows.
pub type Edits = Vec<((&'static str, &'static str), u32)>;
/// Ordered member probes. The first index is local to this frozen problem.
pub type MemberProbe<'a> = dyn Fn(usize, &[u16]) -> Option<u64> + 'a;
pub(super) type Members = dyn Fn(usize, &MemberProbe<'_>) -> Vec<Edits> + Send + Sync;
pub(super) type Focus = dyn Fn(&'static str, &Probe<'_>) -> Edits + Send + Sync;

const OP_TAG: u64 = 0x100;
const REDUCE_TAG: u64 = 0x200;
const VAR_TAG: u64 = 0x300;
const LIFT_TAG: u64 = 0x400;

const REAL_TAG: u64 = 1;
const INT_TAG: u64 = 2;
const MASK_TAG: u64 = 3;
const UNIFORM_TAG: u64 = 4;
const BUFFER_TAG: u64 = 5;
const REF_TAG: u64 = 6;
const APPLY_TAG: u64 = 7;
const PARAM_TAG: u64 = 8;
const PARTITION_TAG: u64 = 9;
const EXTENT_TAG: u64 = 10;
const COLLECT_TAG: u64 = 11;
const AT_TAG: u64 = 12;
const PAIR_TAG: u64 = 13;
const PRECISION_TAG: u64 = 14;

pub(crate) fn token(term: Term<'_>, path: &[u16]) -> Option<u64> {
    let n = term.node();
    if let Some((&port, next)) = path.split_first() {
        let child = match n.get() {
            ExprData::Ref(r) | ExprData::Apply(r) if port == u16::MAX => r.kernel().term(),
            _ => term.at(n.children().nth(usize::from(port))?),
        };
        return token(child, next);
    }
    Some(match n.get() {
        ExprData::Op(op) => OP_TAG + u64::from(op.marshal().to_bytes()[0]),
        ExprData::Reduce(h) => {
            REDUCE_TAG + u64::from(h.fold().combine_op().marshal().to_bytes()[0])
        }
        ExprData::Var(i) => VAR_TAG + u64::from(*i),
        ExprData::Const(Lit::Real(_)) => REAL_TAG,
        ExprData::Const(Lit::Int(_)) => INT_TAG,
        ExprData::Const(Lit::Mask(_)) => MASK_TAG,
        ExprData::Uniform(_) => UNIFORM_TAG,
        ExprData::Buffer(_) => BUFFER_TAG,
        ExprData::Ref(_) => REF_TAG,
        ExprData::Apply(_) => APPLY_TAG,
        ExprData::Param(_) => PARAM_TAG,
        ExprData::Precision(_) => PRECISION_TAG,
        ExprData::Placeholder(_) => panic!("local attention requires a closed binder"),
    })
}

/// Encode an e-node into the same probe token space as [`token`]. Graph-only
/// nodes have distinct tags; neither class ids nor insertion order are inputs.
#[must_use]
pub(crate) fn node_token(node: &ENode) -> u64 {
    match node {
        ENode::Op { op, .. } => OP_TAG + u64::from(op.marshal().to_bytes()[0]),
        ENode::Shift { direction, .. } => {
            OP_TAG + u64::from(direction.op().marshal().to_bytes()[0])
        }
        ENode::Derivative { .. } => {
            OP_TAG + u64::from(crate::ir::OpKind::Dwrt.marshal().to_bytes()[0])
        }
        ENode::Reduce { header, .. } => {
            REDUCE_TAG + u64::from(header.fold().combine_op().marshal().to_bytes()[0])
        }
        ENode::Var(i) => VAR_TAG + u64::from(*i),
        ENode::Const(Lit::Real(_)) => REAL_TAG,
        ENode::Const(Lit::Int(_)) => INT_TAG,
        ENode::Const(Lit::Mask(_)) => MASK_TAG,
        ENode::Uniform(_) => UNIFORM_TAG,
        ENode::Buffer(_) => BUFFER_TAG,
        ENode::Ref { .. } => REF_TAG,
        ENode::Param(_) => PARAM_TAG,
        ENode::Partition { .. } => PARTITION_TAG,
        ENode::Extent(_) => EXTENT_TAG,
        ENode::Collect { .. } => COLLECT_TAG,
        ENode::At { .. } => AT_TAG,
        ENode::Pair(_) => PAIR_TAG,
        ENode::Lift { op, .. } => LIFT_TAG + u64::from(op.marshal().to_bytes()[0]),
    }
}

/// Read one exact member, then its ordered operand ports. After a port,
/// [MAX, i] picks the ith alternative instead of its first representative.
/// Path length, not graph depth, bounds work even on a cyclic e-class.
pub(crate) fn member<'a>(
    graph: &'a FrozenGraph,
    mut node: &'a ENode,
    mut path: &[u16],
) -> Option<u64> {
    while let Some((&port, tail)) = path.split_first() {
        let class = *node.children_slice().get(usize::from(port))?;
        let index;
        (index, path) = match tail {
            [u16::MAX, i, rest @ ..] => (usize::from(*i), rest),
            _ => (0, tail),
        };
        node = graph.nodes(class).nth(index)?;
    }
    Some(node_token(node))
}

pub(crate) fn class(graph: &FrozenGraph, id: EClassId, path: &[u16]) -> Option<u64> {
    let (i, path) = match path {
        [u16::MAX, i, rest @ ..] => (usize::from(*i), rest),
        _ => (0, path),
    };
    member(graph, graph.nodes(id).nth(i)?, path)
}

/// Apply only the queried rows. This avoids cloning the compiler policy
/// or materializing a coefficient table per candidate.
#[derive(Clone, Default)]
pub(crate) struct Local(
    Option<Arc<Edits>>,
    #[cfg(feature = "provenance-journal")] Option<ReadRow>,
);

/// Deferred receipt. The compiler reads only some of a local projection's rows.
#[cfg(feature = "provenance-journal")]
pub type ReadRow = Arc<dyn Fn(&'static str) + Send + Sync>;
#[cfg(feature = "provenance-journal")]
pub(super) type ReadProbe = dyn Fn(&'static str, &Probe<'_>) -> Option<ReadRow> + Send + Sync;

impl Local {
    pub(crate) fn row<const N: usize>(
        &self,
        site: Site,
        columns: &'static [&'static str],
        mut weights: [u32; N],
    ) -> [u32; N] {
        #[cfg(feature = "provenance-journal")]
        if let Some(read) = &self.1 {
            read(site.row());
        }
        let Some(changes) = &self.0 else {
            return weights;
        };
        let row = site.row();
        let mut seen = [false; N];
        for &((name, col), value) in changes.iter() {
            if name == row {
                let i = columns
                    .iter()
                    .position(|&k| k == col)
                    .expect("unknown local coefficient");
                assert!(!seen[i], "duplicate local coefficient");
                weights[i] = value;
                seen[i] = true;
            }
        }
        weights
    }
}

impl SearchModel {
    /// Demand is repriced identically for all versions of one root. The
    /// projected prices must also be used for incremental validation and replay.
    pub(crate) fn focused_demand(&self, term: Term<'_>) -> Cow<'_, Self> {
        match self.costs.focused_demand(&|path| token(term, path)) {
            Cow::Borrowed(_) => Cow::Borrowed(self),
            Cow::Owned(costs) => Cow::Owned(Self {
                costs,
                ..self.clone()
            }),
        }
    }

    /// Bind a sparse local policy. Graph-capturing policies must never use
    /// saturated graphs obtained for a different set of choices.
    #[must_use]
    pub fn with_focus(
        mut self,
        f: impl Fn(&'static str, &Probe<'_>) -> Edits + Send + Sync + 'static,
    ) -> Self {
        self.extraction_mut().evaluator.members = None;
        self.extraction_mut().evaluator.stable_focus = false;
        self.extraction_mut().evaluator.focus = Some(Arc::new(f));
        self
    }

    /// Install a pure projection of the named scope and ordered operand paths.
    /// The closure must return the same edits for the same inputs throughout
    /// this job. This permits a single selection for related row shapes.
    /// Shared graph caches still treat it as a callback.
    #[must_use]
    pub fn with_fixed_focus(
        self,
        f: impl Fn(&'static str, &Probe<'_>) -> Edits + Send + Sync + 'static,
    ) -> Self {
        let mut model = self.with_focus(f);
        model.extraction_mut().evaluator.stable_focus = true;
        model
    }

    /// Associate each actual coefficient read with its original graph
    /// query. Consumers can retain a small projection of the borrowed input.
    /// The batched and scalar policy both use the same receipt.
    ///
    /// # Panics
    /// Requires an installed local function and a single read observer.
    #[cfg(feature = "provenance-journal")]
    #[must_use]
    pub fn observe_local_reads(
        mut self,
        f: impl Fn(&'static str, &Probe<'_>) -> Option<ReadRow> + Send + Sync + 'static,
    ) -> Self {
        assert!(self.has_focus(), "missing focus policy");
        let read = &mut self.extraction_mut().evaluator.read_probe;
        assert!(read.is_none(), "duplicate local read observer");
        *read = Some(Arc::new(f));
        self
    }

    /// Observe all local queries, retaining the installed scalar and batched
    /// implementations and their sharing contract. The observer is read-only.
    ///
    /// # Panics
    /// Requires a model with a local policy.
    #[cfg(feature = "provenance-journal")]
    #[must_use]
    pub fn observe_focus(
        mut self,
        observe: impl Fn(&'static str, &Probe<'_>) + Send + Sync + 'static,
    ) -> Self {
        let evaluator = &mut self.extraction_mut().evaluator;
        let f = evaluator.focus.take().expect("missing focus policy");
        let trace = Arc::new(observe);
        let scalar = Arc::clone(&trace);
        evaluator.focus = Some(Arc::new(move |scope, query| {
            scalar(scope, query);
            f(scope, query)
        }));
        if let Some(batch) = evaluator.members.take() {
            evaluator.members = Some(Arc::new(move |count, probe| {
                for i in 0..count {
                    trace("extract", &|path| probe(i, path));
                }
                batch(count, probe)
            }));
        }
        self
    }

    /// Install the batched form of the same fixed extraction policy.
    /// The callback returns one coefficient patch per frozen member in order.
    ///
    /// # Panics
    /// The scalar policy must be fixed and installed first.
    #[must_use]
    pub fn with_member_program(
        mut self,
        f: impl Fn(usize, &MemberProbe<'_>) -> Vec<Edits> + Send + Sync + 'static,
    ) -> Self {
        let evaluator = &mut self.extraction_mut().evaluator;
        assert!(
            evaluator.stable_focus && evaluator.focus.is_some(),
            "missing fixed scalar policy"
        );
        evaluator.members = Some(Arc::new(f));
        self
    }

    /// Only deterministic policies can make a joint extraction decision.
    pub(crate) fn fixed_row_policy(&self) -> bool {
        let e = self.evaluator();
        e.scheduler.is_none() && e.binding_rank.is_none() && (e.focus.is_none() || e.stable_focus)
    }

    /// Whether the current policy reads ordered subgraph paths.
    #[must_use]
    pub fn has_focus(&self) -> bool {
        self.evaluator().has_local_focus()
    }

    /// Project the policy onto this root, without traversing unrelated sites.
    #[must_use]
    pub fn focused(&self, scope: &'static str, term: Term<'_>) -> Cow<'_, Self> {
        self.focused_query(scope, &|path| token(term, path))
    }

    /// Return the sparse local edits for a native probe. A caller can intern
    /// repeated edits without first copying and reweighting an entire model.
    #[must_use]
    pub fn focus_edits(&self, scope: &'static str, probe: &Probe<'_>) -> Edits {
        self.evaluator()
            .local(scope, probe)
            .0
            .map(Arc::unwrap_or_clone)
            .unwrap_or_default()
    }

    /// Use a native graph view where the input has already been lowered.
    ///
    /// # Panics
    /// Rejects missing or duplicate coefficient names.
    #[must_use]
    pub fn focused_query(&self, scope: &'static str, probe: &Probe<'_>) -> Cow<'_, Self> {
        if self.has_focus() {
            let updates = self.focus_edits(scope, probe);
            if !updates.is_empty() {
                return Cow::Owned(
                    self.reweighted(updates)
                        .expect("invalid local decision weights"),
                );
            }
        }
        Cow::Borrowed(self)
    }
}

impl super::CostModel {
    pub(crate) fn focused_demand(&self, probe: &Probe<'_>) -> Cow<'_, Self> {
        use super::{guard, trips};
        let policy = &self.extraction;
        let local = policy.evaluator.local("extract", probe);
        let guard = local.row(Site::Arms, guard::COLUMNS, policy.guard.row());
        let trips = local.row(Site::Trips, trips::COLUMNS, policy.trips.row());
        if guard == policy.guard.row() && trips == policy.trips.row() {
            return Cow::Borrowed(self);
        }
        let mut model = self.clone();
        model.extraction.guard = guard::Weights::from_row(guard);
        model.extraction.trips = trips::Weights::from_row(trips);
        Cow::Owned(model)
    }
}

impl Evaluator {
    pub(crate) fn local(&self, scope: &'static str, probe: &Probe<'_>) -> Local {
        let Some(f) = self.focus.as_ref() else {
            return Local::default();
        };
        let updates = f(scope, probe);
        for &((row, _), _) in &updates {
            assert!(
                !super::budget(row),
                "a subgraph gate cannot alter fixed budget row {row}"
            );
        }
        Local(
            (!updates.is_empty()).then(|| Arc::new(updates)),
            #[cfg(feature = "provenance-journal")]
            self.read_probe.as_ref().and_then(|f| f(scope, probe)),
        )
    }

    pub(crate) fn members(&self, p: super::super::and_or::Problem<'_>) -> Option<Vec<Local>> {
        let batch = self.members.as_ref()?;
        let graph = p.graph();
        let get = |i| p.egraph().node(graph.member_id(i));
        let rows = batch(graph.slot_count(), &|i, path| {
            member(p.egraph(), get(i), path)
        });
        assert_eq!(
            rows.len(),
            graph.slot_count(),
            "incomplete member projection"
        );
        let verify = std::env::var_os("PF_VERIFY_MEMBERS").is_some();
        Some(
            rows.into_iter()
                .enumerate()
                .map(|(i, edits)| {
                    if verify {
                        let oracle = self.candidate(p.egraph(), get(i));
                        assert_eq!(
                            edits.as_slice(),
                            oracle.0.as_deref().map_or(&[][..], Vec::as_slice),
                            "member {i} differs"
                        );
                    }
                    assert!(
                        edits.iter().all(|((row, _), _)| !super::budget(row)),
                        "member program changed a budget"
                    );
                    Local(
                        (!edits.is_empty()).then(|| Arc::new(edits)),
                        #[cfg(feature = "provenance-journal")]
                        self.read_probe
                            .as_ref()
                            .and_then(|f| f("extract", &|path| member(p.egraph(), get(i), path))),
                    )
                })
                .collect(),
        )
    }

    pub(crate) fn candidate(&self, graph: &FrozenGraph, node: &ENode) -> Local {
        self.local("extract", &|path| member(graph, node, path))
    }

    pub(crate) fn has_local_focus(&self) -> bool {
        self.focus.is_some()
    }

    pub(crate) fn focused_row<const N: usize>(
        &self,
        scope: &'static str,
        probe: &Probe<'_>,
        super::Observation {
            site,
            columns,
            weights: prior,
            ..
        }: super::Observation<'_>,
    ) -> [u32; N] {
        self.local(scope, probe).row(
            site,
            columns,
            prior.try_into().expect("coefficient row length"),
        )
    }
}

#[cfg(all(test, feature = "provenance-journal"))]
#[test]
fn observation_preserves_batches_and_reports_only_consumed_rows() {
    use crate::search::egraph::{EGraph, and_or::Frozen};
    use std::sync::Mutex;

    let mut graph = EGraph::new();
    let x = graph.add(ENode::Var(0));
    let y = graph.add(ENode::Var(1));
    let root = graph.add(ENode::apply(crate::ir::OpKind::Add, &[x, y]));
    graph.rebuild();
    let frozen = Frozen::new(graph.as_frozen(), root);
    let queries = Arc::new(Mutex::new(Vec::new()));
    let reads = Arc::new(Mutex::new(Vec::new()));
    let inputs = Arc::clone(&queries);
    let consumed = Arc::clone(&reads);
    let model = SearchModel::default()
        .with_fixed_focus(|_, _| vec![])
        .with_member_program(|count, _| vec![vec![]; count])
        .observe_focus(move |scope, probe| {
            inputs.lock().unwrap().push((scope, probe(&[0])));
        })
        .observe_local_reads(move |scope, probe| {
            let left = probe(&[0]);
            let log = Arc::clone(&consumed);
            Some(Arc::new(move |row| {
                log.lock().unwrap().push((scope, left, row))
            }))
        });
    assert!(model.fixed_row_policy());
    let scalar = model.evaluator().local("frame", &|_| None);
    let batch = model
        .evaluator()
        .members(frozen.problem())
        .expect("lost packed policy");
    assert_eq!(batch.len(), 3);
    assert!(reads.lock().unwrap().is_empty());
    let left = member(graph.as_frozen(), graph.nodes(root).next().unwrap(), &[0]);
    assert!(left.is_some());
    let seen = queries.lock().unwrap();
    assert!(seen.contains(&("frame", None)));
    assert!(seen.contains(&("extract", left)));
    assert!(seen.contains(&("extract", None)));
    drop(seen);
    let read = |local: &Local| local.row(Site::Arms, super::guard::COLUMNS, [2, 1]);
    assert_eq!(read(batch.last().unwrap()), [2, 1]);
    assert_eq!(read(&scalar), [2, 1]);
    let row = Site::Arms.row();
    assert_eq!(
        *reads.lock().unwrap(),
        [("extract", left, row), ("frame", None, row)]
    );
}
