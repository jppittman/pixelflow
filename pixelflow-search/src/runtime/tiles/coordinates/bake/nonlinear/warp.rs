//! Factor the reachable static component of each named projection over
//! its two evaluated arguments. No inverse or Jacobian is required. The
//! caller can use unrelated nonlinear maps for different readers.
use super::*;
use crate::runtime::tiles::LinkedCall;
use std::collections::BTreeSet;

const X: u8 = 1;
const Y: u8 = 2;
const OPEN: u8 = 4;
const BOTH: u8 = X | Y;

// Relative to a *particular* use. Treat the two caller arguments as leaves.
// Any other route to a varying input keeps the residual on the original grid.
fn inputs(n: Term<'_>, used: &SideTable<u8>) -> u8 {
    match *n {
        ExprData::Const(_) => 0,
        ExprData::Op(op) if !matches!(op, OpKind::Dwrt | OpKind::RawGather | OpKind::Gather) => {
            n.children().fold(0, |acc, c| acc | used[c])
        }
        _ => OPEN,
    }
}

fn boundaries(a: &ExprArena, roots: &[ExprId], args: [ExprId; 2]) -> Vec<ExprId> {
    let mut used = a.dag().side_table(0);
    for n in a.dag().iter() {
        let id = a.id_of(n);
        used[n] = if id == args[0] {
            X
        } else if id == args[1] {
            Y
        } else {
            inputs(n, &used)
        };
    }
    let mut marked = a.dag().side_table(false);
    for &r in roots {
        marked[a.at(r)] = true;
    }
    let mut out = Vec::new();
    for n in a.dag().iter().rev() {
        if !marked[n] {
            continue;
        }
        if used[n] == BOTH {
            out.push(a.id_of(n));
        } else if used[n] & OPEN != 0 && used[n] & BOTH == BOTH {
            for c in n.children() {
                marked[c] = true;
            }
        }
    }
    out
}

// A useful cut may lie inside a two-coordinate surface. Split the
// disconnected single-coordinate fragments wherever they join the other
// coordinate, a changing value, or a discrete operation. A projected
// sample may never become a selector, label or address.
fn profiles(a: &ExprArena, roots: &[ExprId], args: [ExprId; 2]) -> BTreeSet<ExprId> {
    let mut used = a.dag().side_table(0);
    let mut eligible = a.dag().side_table(false);
    for n in a.dag().iter() {
        let id = a.id_of(n);
        if args.contains(&id) {
            used[n] = if id == args[0] { X } else { Y };
            eligible[n] = true;
        } else {
            used[n] = inputs(n, &used);
            eligible[n] = match *n {
                ExprData::Const(_) => true,
                ExprData::Op(
                    OpKind::Add
                    | OpKind::Mul
                    | OpKind::Sub
                    | OpKind::Neg
                    | OpKind::MulAdd
                    | OpKind::Sin
                    | OpKind::Cos,
                ) => n.children().all(|c| eligible[c]),
                _ => false,
            };
        }
    }
    let mut marked = a.dag().side_table(false);
    for &r in roots {
        marked[a.at(r)] = true;
    }
    let mut out = BTreeSet::new();
    for n in a.dag().iter().rev() {
        if !marked[n] || args.contains(&a.id_of(n)) {
            continue;
        }
        if matches!(used[n], X | Y) && eligible[n] {
            out.insert(a.id_of(n));
        } else {
            for c in n.children() {
                marked[c] = true;
            }
        }
    }
    out
}

impl crate::runtime::tiles::FramePrices<'_> {
    /// Reconstruct a shared two-coordinate producer and its signed support
    /// for *authorized* filtering. Every preimage is checked by substitution.
    /// These calls are never admitted as exact integer coordinate tables.
    #[must_use]
    pub fn displaced(
        self,
        a: &ExprArena,
        root: ExprId,
        calls: &[LinkedCall],
    ) -> Vec<(LinkedCall, [[i64; 2]; 2])> {
        let extent = self.extent;
        let mut groups = BTreeMap::<_, Vec<_>>::new();
        for c in calls {
            if c.args[0] != c.args[1] && c.callee.variance() == pixelflow_ir::Variance::COORDS {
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
        for n in a.dag().iter().rev().filter(|n| live[*n]) {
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
            for result in profiles(a, &roots, args)
                .into_iter()
                .filter(|&id| !protected[a.at(id)])
            {
                let local = abstract_body(a, result, args.map(Some));
                let callee = pixelflow_ir::KernelStore::intern(&local);
                let axes = callee.variance();
                assert!(
                    matches!(axes, pixelflow_ir::Variance::X | pixelflow_ir::Variance::Y),
                    "profile lost its one varying input"
                );
                let intervals = args.map(|id| {
                    let [lo, hi] = bounds.support(id).expect("missing finite profile bound");
                    [lo - 1, hi + 1]
                });
                let hull = Box2(axes.project_coordinates(intervals, [0, 0]));
                hulls
                    .entry(callee.key())
                    .and_modify(|v| v.include(hull))
                    .or_insert(hull);
                out.push(LinkedCall {
                    callee,
                    args,
                    result,
                });
            }
            let sites: BTreeSet<_> = boundaries(a, &roots, args)
                .into_iter()
                .filter(|&id| !protected[a.at(id)])
                .collect();
            if sites.is_empty() {
                continue;
            }
            let mut domain = bounds.visible(root, args, &sites);
            if trace {
                eprintln!("WARP_BOUNDS {args:?} {domain:?} {sites:?}");
            }
            for axis in &mut domain {
                axis[0] -= 1;
                axis[1] += 1;
            }
            if domain.iter().any(|[lo, hi]| lo > hi) {
                continue;
            }
            let hull = Box2(domain);
            if hull.grid().is_none() {
                continue;
            }
            for result in sites {
                let local = abstract_body(a, result, args.map(Some));
                let callee = pixelflow_ir::KernelStore::intern(&local);
                hulls
                    .entry(callee.key())
                    .and_modify(|v| v.include(hull))
                    .or_insert(hull);
                out.push(LinkedCall {
                    callee,
                    args,
                    result,
                });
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
