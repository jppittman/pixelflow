//! Factor a family of masked reductions by simultaneous quotient of
//! the demand and binder. For distinct quotient classes, comparison is
//! independent of both remainders. Coincident classes retain the predicate.
use super::{EClassId, EGraph, ENode, Vocabulary, insert};
use pixelflow_ir::{ExprArena, ExprData, Fold, Kernel, Monoid, OpKind};

/// Three possible order cells, indexed by the sign of binder minus demand.
/// Union and intersection of masks act on cells, with no value inspection.
#[derive(Clone, Copy, Debug)]
pub struct Cells(u8);
impl Cells {
    #[must_use]
    pub fn contains(self, left: u32, right: u32) -> bool {
        self.0
            & (if left < right {
                1
            } else if left == right {
                2
            } else {
                4
            })
            != 0
    }
    /// Take the meet over all choices of low digits. Each complete
    /// block contributes once on the quotient. Subtract those occurrences
    /// before constructing the residual at the original scale.
    #[must_use]
    pub fn split(self, r: usize) -> Split {
        assert!(r.is_power_of_two() && (2..=CAPACITY).contains(&r));
        let mut shared = 0;
        let mut residual = vec![0u16; r];
        for (a, b, bit) in [(0, 1, 1), (0, 0, 2), (1, 0, 4)] {
            let groups = (0..r)
                .map(|v| {
                    (
                        Some(()),
                        (0..r)
                            .filter(|&u| self.contains((a * r + u) as u32, (b * r + v) as u32))
                            .map(|u| (u, 1))
                            .collect(),
                    )
                })
                .collect();
            let (common, rests) = super::occurrences::match_groups(groups);
            let block = &common[&()];
            if block.len() == r {
                shared |= bit;
                assert!(rests.iter().all(Vec::is_empty));
                continue;
            }
            // Only whole blocks descend. Partial meets stay at this level.
            for (v, rest) in rests.iter().enumerate() {
                for &(u, count) in block.iter().chain(rest) {
                    assert_eq!(a, b, "mixed off-diagonal cell");
                    assert_eq!(count, 1);
                    residual[u] |= 1 << v;
                }
            }
        }
        Split {
            common: Cells(shared),
            residual,
        }
    }
}

/// The indexed counterpart of a common operand bag and its residuals.
pub struct Split {
    pub common: Cells,
    pub residual: Vec<u16>,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn split_preserves_each_occurrence_exactly_once() {
        for bits in 0..8 {
            let predicate = Cells(bits);
            for r in (1..=CAPACITY.ilog2()).map(|k| 1usize << k) {
                let split = predicate.split(r);
                for i in 0..19usize {
                    for j in 0..23usize {
                        let shared = split.common.contains((i / r) as u32, (j / r) as u32);
                        let extra = i / r == j / r && split.residual[i % r] & (1 << (j % r)) != 0;
                        assert_eq!(
                            u8::from(shared) + u8::from(extra),
                            u8::from(predicate.contains(i as u32, j as u32))
                        );
                    }
                }
            }
        }
    }
}
fn classify(g: &EGraph, c: EClassId, i: u8, depth: u8) -> Option<Cells> {
    if depth == 0 {
        return None;
    }
    g.nodes(c).find_map(|node| {
        let (a, b) = node.binary_operands()?;
        let op = node.op()?;
        if matches!(op, OpKind::BitAnd | OpKind::BitOr) {
            let l = classify(g, a, i, depth - 1)?.0;
            let r = classify(g, b, i, depth - 1)?.0;
            return Some(Cells(if op == OpKind::BitAnd { l & r } else { l | r }));
        }
        let var = |id, v| g.nodes(id).any(|n| matches!(n,ENode::Var(j) if *j==v));
        let bits = match op {
            OpKind::Lt => 1,
            OpKind::Eq => 2,
            OpKind::Gt => 4,
            OpKind::Le => 3,
            OpKind::Ne => 5,
            OpKind::Ge => 6,
            _ => return None,
        };
        if var(a, i) && var(b, 0) {
            Some(Cells(bits))
        } else if var(a, 0) && var(b, i) {
            Some(Cells((bits & 1) << 2 | (bits & 2) | (bits & 4) >> 2))
        } else {
            None
        }
    })
}

/// Common operands are identified by the same binder-only expression.
/// A reduction's domain and the selected occurrence set remain separate.
pub struct Family {
    pub op: Monoid,
    pub selected: Cells,
    pub values: Kernel,
    pub width: usize,
    pub terms: usize,
}
impl Family {
    #[must_use]
    pub fn derive(k: &Kernel, width: usize) -> Option<Self> {
        if !(2..=Fold::EXACT_BOUND as usize).contains(&width) || k.root().kind() != OpKind::Reduce {
            return None;
        }
        let linked = k.linked();
        let mut arena = ExprArena::new();
        let root = arena.splice_term(linked.term());
        let ExprData::Reduce(header) = *arena.at(root) else {
            return None;
        };
        let range = header.known_range()?;
        let fold = header.fold();
        let op = fold.monoid();
        let unit = op.identity().real()?;
        let binder = fold.binder().var();
        let bounds = range.range();
        if range.stride() != 1 || range.is_empty() || bounds.end > Fold::EXACT_BOUND {
            return None;
        }
        let body = arena.at(root).children().next()?;
        if body.kind() != OpKind::If {
            return None;
        }
        let mut pieces = body.children();
        let predicate = pieces.next()?;
        let value = pieces.next()?;
        let other = pieces.next()?;
        let (value, invert) = if *other == ExprData::Const(op.identity()) {
            (value, false)
        } else if *value == ExprData::Const(op.identity()) {
            (other, true)
        } else {
            return None;
        };
        // Prevent capture when turning the free reduction index into X.
        if value.descendants().any(|n| {
            matches!(
                *n,
                ExprData::Reduce(_) | ExprData::Var(0 | 1) | ExprData::Param(_)
            )
        }) {
            return None;
        }
        let mut graph = EGraph::new();
        let mask = insert(
            arena.term(arena.id_of(predicate)),
            &mut graph,
            Vocabulary::Runtime,
        )
        .ok()?;
        let mut selected = classify(&graph, mask, binder, 12)?;
        if invert {
            selected.0 ^= 7;
        }
        if selected.split(2).common.0 == 0 || selected.0 == 7 {
            return None;
        }
        let value = arena.id_of(value);
        let x = arena.push_var(0);
        let source = arena.substitute_vars_with(value, &[(binder, x)]);
        let (arena, root) = arena.compact(source);
        let mut values = Kernel::from_parts(arena, root);
        for (id, data) in linked.buffer_data() {
            values = values.with_buffer_data(id, data.clone());
        }
        let extent = width.max(bounds.end as usize);
        if bounds.start > 0 || bounds.end < extent as u64 {
            let x = Kernel::x();
            let inside = x
                .ge(&Kernel::constant(bounds.start as f32))
                .and(&x.lt(&Kernel::constant(bounds.end as f32)));
            values = inside.select(values, Kernel::constant(unit));
        }
        Some(Self {
            op,
            selected,
            values,
            width: extent,
            terms: range.len() as usize,
        })
    }
}

use super::{
    Limits, Rewrite, RewriteAction, RootShapes, RuleSet, Saturation, SaturationStop,
    fold_rules::{HeadNode, HeadRef, Plan},
};
// One residual bit per output digit. A lowering limit, not a list of factors.
const CAPACITY: usize = u16::BITS as usize;
struct Price {
    root_width: u32,
    direct: usize,
    setup: usize,
}
impl super::CostFunction for Price {
    fn node_cost(&self, node: &ENode, _: Option<OpKind>) -> usize {
        let &ENode::Partition {
            width,
            demand,
            radix,
            inner,
            ..
        } = node
        else {
            panic!("non-domain node in schedule")
        };
        if radix == 0 {
            // Only the original direct kernel is available as an executable leaf.
            return if width == self.root_width && self.setup != 0 {
                self.direct
            } else {
                usize::MAX / 2
            };
        }
        let r = radix as usize;
        if r > CAPACITY {
            return usize::MAX / 2;
        }
        // Wider residual expressions are substantially more expensive to JIT.
        // Scale cold costs together to leave headroom on 32-bit targets.
        let launch = self.setup * r * r + 500;
        let work = launch
            + demand as usize * (5 * r + 10)
            + if inner.is_some() {
                launch + width as usize * 6
            } else {
                0
            };
        if self.setup == 0 {
            work
        } else {
            work.div_ceil(8)
        }
    }
}

/// D(n) = D(ceil(n/2)) × D(2), with the last cell padded by the unit.
/// Both the binder and demand use the same digit. All masks are certified
/// by the shared occurrence matcher before quotienting.
struct Bisect;
impl Rewrite for Bisect {
    fn name(&self) -> &str {
        "domain-bisect"
    }
    fn root_shapes(&self) -> RootShapes {
        RootShapes::Any
    }
    fn apply(&self, _: &EGraph, _: EClassId, node: &ENode) -> Option<RewriteAction> {
        let ENode::Partition {
            width,
            demand,
            cells,
            radix: 0,
            inner: None,
        } = *node
        else {
            return None;
        };
        assert!(width >= 2);
        let mut nodes = vec![];
        let inner = (width > 2).then(|| {
            nodes.push(HeadNode::Partition {
                width: width.div_ceil(2),
                demand: demand.div_ceil(2),
                cells: Cells(cells).split(2).common.0,
                radix: 0,
                inner: None,
            });
            HeadRef::Plan(0)
        });
        let root = HeadRef::Plan(nodes.len() as u32);
        nodes.push(HeadNode::Partition {
            width,
            demand,
            cells,
            radix: 2,
            inner,
        });
        Some(RewriteAction::Plan(Plan { nodes, root }))
    }
}
/// (Q × B) × A ≅ Q × (B × A). Lexicographic order and unit padding
/// are preserved because ceil(ceil(n/a)/b) = ceil(n/(ab)).
struct Reassociate;
impl Rewrite for Reassociate {
    fn name(&self) -> &str {
        "domain-reassociate"
    }
    fn root_shapes(&self) -> RootShapes {
        RootShapes::Any
    }
    fn apply(&self, g: &EGraph, id: EClassId, node: &ENode) -> Option<RewriteAction> {
        let ENode::Partition {
            width,
            demand,
            cells,
            radix: a,
            inner: Some(child),
        } = *node
        else {
            return None;
        };
        for n in g.nodes(child) {
            let ENode::Partition {
                width: w,
                demand: d,
                cells: _,
                radix: b,
                inner,
            } = *n
            else {
                panic!("non-domain child")
            };
            if b == 0 {
                continue;
            }
            assert_eq!((w, d), (width.div_ceil(a), demand.div_ceil(a)));
            let radix = a.checked_mul(b).expect("domain product overflow");
            if g.nodes(id)
                .any(|n| matches!(n,ENode::Partition{radix:r,..} if *r==radix))
            {
                continue;
            }
            return Some(RewriteAction::Create(ENode::Partition {
                width,
                demand,
                cells,
                radix,
                inner,
            }));
        }
        None
    }
}
fn discover(width: u32, demand: u32, cells: Cells, rules: RuleSet) -> (EGraph, EClassId) {
    let mut sat = Saturation::over(rules);
    let root = sat.add(ENode::Partition {
        width,
        demand,
        cells: cells.0,
        radix: 0,
        inner: None,
    });
    let depth = width.next_power_of_two().ilog2() as usize;
    // At each level one unsplit term and at most one product per remaining depth.
    let budget = depth + depth * (depth + 1) / 2;
    let stats = sat.saturate_budgeted(Limits {
        iterations: budget + 1,
        minted: budget * 2,
        applications: None,
    });
    assert_eq!(
        stats.stop,
        SaturationStop::Quiesced,
        "incomplete domain search: {stats:?}"
    );
    (sat.into_graph(), root)
}
impl Family {
    /// Empty digits select direct evaluation for a one-shot demand.
    #[must_use]
    pub fn schedule(&self, demand: usize, cold: bool) -> Vec<u8> {
        assert!((2..=self.width).contains(&demand));
        let (graph, root) = discover(
            self.width as u32,
            demand as u32,
            self.selected,
            RuleSet::new(vec![Box::new(Bisect), Box::new(Reassociate)]),
        );
        let g = &graph;
        let price = Price {
            root_width: self.width as u32,
            direct: (self.terms as u64 * demand as u64)
                .div_ceil(8)
                .min((usize::MAX / 2) as u64) as usize,
            setup: if cold { 2_600_000 } else { 0 },
        };
        let dag = super::extract::extract_dag(g, root, &price);
        let mut digits = vec![];
        let mut next = Some(root);
        while let Some(id) = next {
            let c = g.find(id);
            let idx = dag.choices[c.index()].expect("unpriced domain");
            let &ENode::Partition { radix, inner, .. } =
                g.nodes(c).nth(idx).expect("missing choice")
            else {
                panic!("invalid schedule")
            };
            if radix == 0 {
                assert!(cold && digits.is_empty(), "unlowerable quotient leaf");
            } else {
                assert!(radix as usize <= CAPACITY, "unlowerable product");
                digits.push(radix as u8)
            }
            next = inner;
        }
        digits
    }
}

#[cfg(test)]
mod plans {
    use super::*;
    // Enumerate every path independently, without e-classes or extraction.
    fn costs(n: usize, d: usize, path: &[u8]) -> usize {
        let legal: Vec<u8> = (1..=n.next_power_of_two().min(CAPACITY).ilog2())
            .map(|k| 1 << k)
            .collect();
        let choices = if path.is_empty() {
            legal.as_slice()
        } else {
            &path[..1]
        };
        choices
            .iter()
            .map(|&digit| {
                let r = digit as usize;
                let own = 500 + d * (5 * r + 10);
                if n <= r {
                    assert!(path.len() <= 1);
                    own
                } else {
                    assert_ne!(path.len(), 1);
                    own + 500
                        + n * 6
                        + costs(n.div_ceil(r), d.div_ceil(r), &path[1.min(path.len())..])
                }
            })
            .min()
            .unwrap()
    }
    #[test]
    fn extraction_matches_all_factorizations() {
        let mut mixed = false;
        for n in [2, 3, 7, 9, 17, 64, 257, 1025, 4096] {
            let k = Kernel::sum_over(n, |i| i.lt(&Kernel::x()).select(i, Kernel::constant(0.)));
            for d in [n as usize, (n as usize / 3).max(2)] {
                let f = Family::derive(&k, d).unwrap();
                {
                    let path = f.schedule(d, false);
                    assert!(!path.is_empty());
                    mixed |= path.windows(2).any(|w| w[0] != w[1]);
                    assert_eq!(
                        costs(n as usize, d, &path),
                        costs(n as usize, d, &[]),
                        "{n} {d} {path:?}"
                    );
                }
                assert!(f.schedule(d, true).is_empty());
            }
        }
        assert!(mixed);
        let k = Kernel::sum_over(65536, |i| {
            i.lt(&Kernel::x()).select(i, Kernel::constant(0.))
        });
        let f = Family::derive(&k, 65536).unwrap();
        let cold = f.schedule(65536, true);
        assert!(!cold.is_empty());
        assert_ne!(cold, f.schedule(65536, false));
    }

    #[test]
    fn product_closure_is_generated_by_rewrites() {
        for n in [2u32, 3, 17, 257, 65537, 1 << 24] {
            let (binary, root) = discover(n, n, Cells(3), RuleSet::new(vec![Box::new(Bisect)]));
            assert_eq!(binary.nodes(root).count(), 2);
            for reversed in [true, false] {
                let mut rules: Vec<Box<dyn Rewrite>> =
                    vec![Box::new(Bisect), Box::new(Reassociate)];
                if reversed {
                    rules.reverse()
                }
                let (graph, _) = discover(n, n, Cells(3), RuleSet::new(rules));
                let depth = n.next_power_of_two().ilog2() as usize;
                assert_eq!(graph.class_ids().count(), depth);
                assert_eq!(graph.node_count(), depth + depth * (depth + 1) / 2);
                for class in graph.class_ids() {
                    let mut factors = vec![];
                    for node in graph.nodes(class) {
                        let &ENode::Partition {
                            width,
                            demand,
                            radix,
                            inner,
                            ..
                        } = node
                        else {
                            panic!("unexpected node")
                        };
                        if radix == 0 {
                            continue;
                        }
                        assert_eq!(width, demand);
                        assert_eq!(inner.is_some(), width > radix);
                        if let Some(child) = inner {
                            assert!(graph.nodes(child).all(|n|matches!(n,ENode::Partition{width:w,..} if *w==width.div_ceil(radix))));
                        }
                        factors.push(radix);
                    }
                    factors.sort_unstable();
                    for (i, r) in factors.iter().enumerate() {
                        assert_eq!(*r, 1 << (i + 1))
                    }
                }
            }
        }
    }
}
