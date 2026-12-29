//! Ordered paths through the selected SSA schedule. Definitions are indexed
//! once by value, including live-ins that moved into an enclosing scope.
//! No path list or expression tree is constructed.
use super::{Def, Looping, ScheduledOp, ScopedSchedule, ValueId, structural_children};
use alloc::{borrow::Cow, vec::Vec};
use pixelflow_ir::{Lit, OpKind};
use pixelflow_search::egraph::decision::SearchModel;

pub(super) struct Decisions<'m> {
    model: &'m SearchModel,
    nodes: Vec<Option<Node>>,
}

struct Node {
    token: u64,
    ports: [Option<ValueId>; 3],
}

impl<'m> Decisions<'m> {
    pub(super) fn new<A>(model: &'m SearchModel, nest: &ScopedSchedule<A>) -> Self {
        let mut local = Self {
            model,
            nodes: Vec::new(),
        };
        if model.has_focus() {
            for d in nest
                .body
                .schedule
                .iter()
                .chain(nest.folds.iter().flat_map(|f| &f.schedule))
            {
                local.index(d);
            }
        }
        local
    }

    fn index(&mut self, def: &Def) {
        let i = def.value.0 as usize;
        if self.nodes.len() <= i {
            self.nodes.resize_with(i + 1, || None);
        }
        let mut reads = structural_children(&def.op);
        let ports = core::array::from_fn(|_| reads.next());
        assert!(reads.next().is_none(), "unsupported scheduled arity");
        let node = Node {
            token: token(&def.op),
            ports,
        };
        if let Some(prior) = &self.nodes[i] {
            assert_eq!(
                (prior.token, prior.ports),
                (node.token, node.ports),
                "conflicting scheduled values"
            );
        }
        self.nodes[i] = Some(node);
    }

    fn probe(&self, mut value: ValueId, path: &[u16]) -> Option<u64> {
        let node = |v: ValueId| {
            self.nodes[v.0 as usize]
                .as_ref()
                .expect("missing scheduled producer")
        };
        for &port in path {
            value = (*node(value).ports.get(usize::from(port))?)?;
        }
        Some(node(value).token)
    }

    pub(super) fn at(&self, scope: &'static str, value: ValueId) -> Cow<'_, SearchModel> {
        self.model
            .focused_query(scope, &|path| self.probe(value, path))
    }

    #[cfg(test)]
    pub(super) fn isolated(model: &'m SearchModel, defs: &[Def]) -> Self {
        let mut queries = Self {
            model,
            nodes: Vec::new(),
        };
        for d in defs {
            queries.index(d);
        }
        queries
    }
}

// Share IR tokens when the operation survives lowering. Schedule-only
// operations occupy a disjoint range. Slot numbers never enter a token.
fn token(op: &ScheduledOp) -> u64 {
    use ScheduledOp::*;
    let arithmetic = |kind: OpKind| 0x100 + u64::from(kind.marshal().to_bytes()[0]);
    match op {
        Unary(kind, _) => arithmetic((*kind).into()),
        UnaryTranscendental(kind, _) => arithmetic((*kind).into()),
        Binary(kind, ..) => arithmetic((*kind).into()),
        BinaryTranscendental(kind, ..) => arithmetic((*kind).into()),
        Compare(kind, ..) => arithmetic((*kind).into()),
        ShiftImm(kind, ..) => arithmetic((*kind).into()),
        MulAdd(..) => arithmetic(OpKind::MulAdd),
        NegMulAdd(..) => arithmetic(OpKind::NegMulAdd),
        If(..) => arithmetic(OpKind::If),
        Popcount(_) => arithmetic(OpKind::Popcount),
        Dot(kind, ..) => arithmetic(kind.op_kind()),
        Gather2D(..) => arithmetic(OpKind::Gather),
        Reduce {
            looping: Looping::Fold(f),
            ..
        } => 0x200 + u64::from(f.combine_op().marshal().to_bytes()[0]),
        Var(binder) => 0x300 + u64::from(binder.var()),
        Const(Lit::Real(_)) => 1,
        Const(Lit::Int(_)) => 2,
        Const(Lit::Mask(_)) => 3,
        Uniform(..) => 4,
        Table(_) => 5,
        Call(..) => 7,
        Argument(i) => 0x400 + u64::from(*i),
        Gather(..) => 0x500,
        Broadcast(..) => 0x501,
        TableRow(..) => 0x502,
        Shuffle(..) => 0x503,
        SaturatingAdd(..) => 0x504,
        MatrixRows(..) => 0x505,
        MatrixProduct(..) => 0x506,
        LanewiseMatrixProduct(..) => 0x507,
        NibbleColumns(..) => 0x508,
        NibbleProduct(..) => 0x509,
        Context(_) => 0x50a,
        Lanes => 0x50b,
        Write { .. } => 0x50c,
        Seq(..) => 0x50d,
        Reduce {
            looping: Looping::Sweep { .. },
            ..
        } => 0x50e,
        LoadContiguous(..) => 0x50f,
    }
}
