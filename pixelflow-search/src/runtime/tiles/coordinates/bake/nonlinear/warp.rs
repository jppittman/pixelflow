//! Factor the reachable static component of each named projection over
//! its two evaluated arguments. No inverse or Jacobian is required. The
//! caller can use unrelated nonlinear maps for different readers.
use super::*;
use crate::runtime::tiles::LinkedCall;
use std::collections::BTreeSet;

// The supply of local fields is a product. Preserve sharing while abstracting
// each changing argument, then replay the product against the original DAG.
fn product(a: &ExprArena, args: [ExprId; 2], fields: &BTreeSet<ExprId>) -> Vec<Kernel> {
    assert!(!fields.is_empty());
    let mut body = ExprArena::new();
    let inputs = [(args[0], body.push_var(0)), (args[1], body.push_var(1))];
    let outputs: Vec<_> = fields
        .iter()
        .map(|&id| body.splice_replacing(a, id, &inputs))
        .collect();
    let mut proof = ExprArena::new();
    let inverse = inputs.map(|(arg, port)| (port, proof.splice(a, arg)));
    for (&source, &result) in fields.iter().zip(&outputs) {
        assert_eq!(
            proof.splice_replacing(&body, result, &inverse),
            proof.splice(a, source),
            "local product failed substitution"
        );
    }
    let expressions = Kernel::from_roots(body, &outputs);
    assert!(
        expressions
            .iter()
            .all(|k| k.uniforms().is_empty() && k.buffers().is_empty()),
        "local product retained a changing input"
    );
    expressions
}

impl crate::runtime::tiles::LinkedFrame<'_> {
    /// Reconstruct a shared two-coordinate producer and its signed support
    /// for *authorized* filtering. Every preimage is checked by substitution.
    /// These calls are never admitted as exact integer coordinate tables.
    #[must_use]
    pub fn displaced(
        self,
        extent: [u32; 2],
        factor: impl Fn(&ExprArena, &[ExprId], [ExprId; 2]) -> (BTreeSet<ExprId>, BTreeSet<ExprId>),
    ) -> Vec<(LinkedCall, [[i64; 2]; 2])> {
        let Self {
            arena: a,
            root,
            calls,
        } = self;
        let mut groups = BTreeMap::<_, Vec<_>>::new();
        for c in calls {
            if c.args[0] != c.args[1]
                && matches!(
                    c.callee.variance(),
                    pixelflow_ir::Variance::COORDS
                        | pixelflow_ir::Variance::X
                        | pixelflow_ir::Variance::Y
                )
            {
                groups.entry(c.args).or_default().push(c.result);
            }
        }
        let mut bounds = Enclosures::new(a, extent);
        let mut live = a.dag().side_table(false);
        for n in a.at(root).descendants() {
            live[n] = true;
        }
        for n in a.dag().iter().filter(|n| live[*n]) {
            bounds.visit(n);
        }
        // A physical reconstruction must not perturb an exact label or
        // a word reader at another use of the same source node.
        let mut protected = a.dag().side_table(false);
        let mut demanded = a.dag().side_table(false);
        demanded[a.at(root)] = true;
        for n in a.dag().iter().rev() {
            if !demanded[n] {
                continue;
            }
            if n.kind() == OpKind::If && bounds.disjoint_equality(n.kids()[0]) {
                let k = n.kids();
                demanded[k[0]] = true;
                demanded[k[2]] = true;
                protected[k[2]] |= protected[n];
                continue;
            }
            for c in n.children() {
                demanded[c] = true;
            }
            if protected[n]
                || matches!(
                    *n,
                    ExprData::Op(
                        OpKind::Floor
                            | OpKind::Gt
                            | OpKind::Lt
                            | OpKind::Ge
                            | OpKind::Le
                            | OpKind::Eq
                            | OpKind::Ne
                            | OpKind::Ceil
                            | OpKind::Round
                            | OpKind::IntToFloat
                            | OpKind::Lookup
                            | OpKind::RawLookup
                            | OpKind::Dwrt
                            | OpKind::Bits
                            | OpKind::Gather
                            | OpKind::RawGather
                    )
                )
            {
                for c in n.children() {
                    protected[c] = true;
                }
            }
        }
        let trace = std::env::var_os("PF_PATH_AUDIT").is_some();
        let mut out = Vec::new();
        let mut hulls = BTreeMap::<_, Box2>::new();
        for (args, roots) in groups {
            // The caller may compress an arbitrary normalized interval.
            // Only extend the unit-pitch family to signed, drawable-scale
            // arguments, keeping the bounded sampling limit on each side.
            if args.iter().zip(extent).any(|(&id, size)| {
                bounds
                    .support(id)
                    .is_none_or(|[lo, hi]| hi - lo < i64::from(size) || hi - lo >= 16384)
            }) || !args.iter().any(|&id| {
                a.at(id)
                    .descendants()
                    .any(|n| matches!(*n, ExprData::Uniform(_)))
            }) {
                continue;
            }
            let (closed, sampling) = factor(a, &roots, args);
            let fields: BTreeSet<_> = closed.union(&sampling).copied().collect();
            if fields.is_empty() {
                continue;
            }
            let mut surfaces = BTreeSet::new();
            let mut pending = Vec::new();
            for (&result, local) in fields.iter().zip(product(a, args, &fields)) {
                let eligible = demanded[a.at(result)]
                    && !protected[a.at(result)]
                    && (sampling.contains(&result) || span::piecewise(&local));
                if trace {
                    eprintln!(
                        "BODY_FIELD {args:?} {result:?} {:?} {:?} {} {} {:?}",
                        local.root().kind(),
                        local.term().key(),
                        closed.contains(&result),
                        eligible,
                        local.root().descendants().count()
                    );
                }
                if !eligible {
                    continue;
                }
                let callee = pixelflow_ir::KernelStore::intern(&local);
                if callee.variance() == pixelflow_ir::Variance::COORDS {
                    surfaces.insert(result);
                }
                pending.push(LinkedCall {
                    callee,
                    args,
                    result,
                });
            }
            if trace {
                eprintln!(
                    "BODY_PRODUCT {args:?} roots={roots:?} closed={closed:?} samples={} surfaces={}",
                    pending.len(),
                    surfaces.len()
                );
            }
            let full = args.map(|id| bounds.support(id).expect("missing finite projection"));
            let visible = if surfaces.is_empty() {
                full
            } else {
                bounds.visible(root, args, &surfaces)
            };
            for site in pending {
                let axes = site.callee.variance();
                let domain = if axes == pixelflow_ir::Variance::COORDS {
                    visible
                } else {
                    full
                };
                let halo = domain.map(|[lo, hi]| [lo - 1, hi + 1]);
                let hull = Box2(axes.project_coordinates(halo, [0, 0]));
                if hull.grid().is_none() {
                    continue;
                }
                hulls
                    .entry(site.callee.key())
                    .and_modify(|v| v.include(hull))
                    .or_insert(hull);
                if trace {
                    eprintln!(
                        "BODY_OFFER {:?} {:?} {:?} {:?}",
                        site.result,
                        site.callee.key(),
                        axes,
                        hull.0
                    );
                }
                out.push(site);
            }
        }
        out.into_iter()
            .filter_map(|c| {
                let b = hulls[&c.callee.key()];
                b.grid().map(|_| (c, b.0))
            })
            .collect()
    }
}
