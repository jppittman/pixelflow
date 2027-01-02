//! An ordered collection is a fold with [] as identity and concatenation
//! as combiner. Split its body into adjacent pairs. Push pairing down
//! pointwise operators and commute pairs of equal-domain folds.
use crate::ir::Traversal as _;
use super::fold_rules::{HeadNode, HeadRef, Plan};
use super::{
    EClassId as Id, EGraph, ENode as N, FrozenGraph, Rewrite, RewriteAction, RootShapes, Saturation,
};
use crate::ir::fold::{Bound, Fold};
use alloc::{
    collections::{BTreeMap, BTreeSet},
    vec,
    vec::Vec,
};

pub(super) struct PairFolds;
impl Rewrite for PairFolds {
    fn name(&self) -> &str {
        "pair-folds"
    }
    fn root_shapes(&self) -> RootShapes {
        RootShapes::Any
    }
    fn apply(&self, eg: &EGraph, id: Id, node: &N) -> Option<RewriteAction> {
        let N::Pair([a, b]) = *node else { return None };
        for left in eg.nodes(a) {
            let Some((f, Bound::Lit(lo), Bound::Lit(hi), init_a, step_a)) = left.as_fold() else {
                continue;
            };
            if eg.nodes(id).any(|existing| {
                existing.as_fold().is_some_and(|(ef, el, eh, ..)| {
                    (ef, el, eh) == (f, Bound::Lit(lo), Bound::Lit(hi))
                })
            }) {
                continue;
            }
            for right in eg.nodes(b) {
                let Some((g, l, h, init_b, step_b)) = right.as_fold() else {
                    continue;
                };
                if (f, Bound::Lit(lo), Bound::Lit(hi)) != (g, l, h) {
                    continue;
                }
                return Some(RewriteAction::Plan(Plan {
                    nodes: vec![
                        HeadNode::Pair([HeadRef::Class(init_a), HeadRef::Class(init_b)]),
                        HeadNode::Pair([HeadRef::Class(step_a), HeadRef::Class(step_b)]),
                        HeadNode::Fold {
                            fold: f,
                            lo: Bound::Lit(lo),
                            hi: Bound::Lit(hi),
                            init: HeadRef::Plan(0),
                            step: HeadRef::Plan(1),
                        },
                    ],
                    root: HeadRef::Plan(2),
                }));
            }
        }
        None
    }
}

pub(super) mod products;

/// The same row and column collection heads serve symbolic SIMD grouping
/// and bound, whole-demand product search. Extents stay symbolic in the
/// scalar cache. Only the graph owned by a finite demand binds its column.
struct Ordered {
    row: Id,
    col: Id,
    w: Id,
}
fn ordered(eg: &mut EGraph, root: Id) -> Ordered {
    let w = eg.add(N::Extent(0));
    let h = eg.add(N::Extent(1));
    let col = eg.add(N::Collect {
        axis: 0,
        block: 1,
        children: [root, w],
    });
    let row = eg.add(N::Collect {
        axis: 1,
        block: 1,
        children: [col, h],
    });

    Ordered { row, col, w }
}

pub(crate) struct Walk {
    row: Id,
    packs: BTreeMap<(Id, u32, u32), Id>,
}

impl Walk {
    pub(crate) fn heap_bytes(&self) -> usize {
        self.packs.len() * (core::mem::size_of::<(Id, u32, u32)>() + core::mem::size_of::<Id>())
    }
}

fn pack(
    eg: &mut EGraph,
    table: &mut BTreeMap<(Id, u32, u32), Id>,
    id: Id,
    start: u32,
    count: u32,
) -> Id {
    let key = (id, start, count);
    if let Some(&v) = table.get(&key) {
        return v;
    }
    let n = if count == 1 {
        N::At {
            offset: start,
            body: id,
        }
    } else {
        let h = count / 2;
        let a = pack(eg, table, id, start, h);
        let b = pack(eg, table, id, start + h, h);
        N::Pair([a, b])
    };
    let v = eg.add(n);
    table.insert(key, v);
    v
}

pub(crate) fn derive(eg: &mut Saturation, root: Id, rule: super::RuleIdx) -> Option<Walk> {
    // Leave the scalar fallback intact on a graph without room for a
    // product. Each visited operation introduces at most four operands
    // (including itself) with seven tree nodes and three lifted uses.
    const SPINE_LIMIT: usize = 256;
    if eg.num_classes() + 64 * SPINE_LIMIT >= super::HARD_MINTED_LIMIT {
        return None;
    }
    let root = eg.find(root);
    let mut visited = BTreeSet::new();
    let mut stack = vec![root];
    let mut spine = Vec::new();
    // Only distribute as far as the outer reductions. The inside of
    // a reduction is an arbitrary scalar expression, shared by At leaves.
    while let Some(id) = stack.pop() {
        let id = eg.find(id);
        if !visited.insert(id) {
            continue;
        }
        let has_fold = eg.nodes(id).any(|n| matches!(n, N::Fold { .. }));
        for n in eg.nodes(id) {
            let node = eg.canonical_node(*n);
            if has_fold && !matches!(node, N::Fold { .. }) {
                continue;
            }
            if let N::Op { .. } = node {
                stack.extend_from_slice(node.children_slice());
            } else if let Some((_, _, _, init, _)) = node.as_fold() {
                stack.push(init);
            }
            if matches!(node, N::Op { .. } | N::Fold { .. }) {
                if spine.len() == SPINE_LIMIT {
                    return None;
                }
                spine.push((id, node));
            }
        }
    }
    let Ordered { row, col, w } = ordered(eg, root);
    let mut packs = BTreeMap::new();
    let mut folds = BTreeSet::new();
    for &(id, node) in &spine {
        if let Some((f, l, h, init, step)) = node.as_fold() {
            if !matches!((l, h), (Bound::Lit(_), Bound::Lit(_))) {
                continue;
            }
            folds.insert(id);
            for offset in 0..4 {
                let a = pack(eg, &mut packs, id, offset, 1);
                let pi = pack(eg, &mut packs, init, offset, 1);
                let ps = pack(eg, &mut packs, step, offset, 1);
                let r = eg.add(N::fold(f, [l, h], [pi, ps]));
                eg.union(a, r);
            }
        }
    }
    eg.rebuild();
    for count in [2, 4] {
        let body = pack(eg, &mut packs, root, 0, count);
        let grouped = eg.add(N::Collect {
            axis: 0,
            block: count,
            children: [body, w],
        });
        eg.union(col, grouped);
        for start in (0..4).step_by(count as usize) {
            for &(id, node) in &spine {
                let N::Op { op, mut children } = node else {
                    continue;
                };
                // Pair(f(a,b),f(c,d)) = Lift(f,Pair(a,c),Pair(b,d)).
                for c in children.iter_mut() {
                    *c = pack(eg, &mut packs, *c, start, count);
                }
                let pair = pack(eg, &mut packs, id, start, count);
                let lift = eg.add(N::Lift { op, children });
                eg.union(pair, lift);
            }
            eg.rebuild();
            for &id in &folds {
                let pair = pack(eg, &mut packs, id, start, count);
                loop {
                    let before = eg.nodes(pair).count();
                    let tags: Vec<_> = eg.tags(pair).collect();
                    for tag in tags {
                        eg.apply_single_rule(rule, pair, tag);
                    }
                    eg.rebuild();
                    if eg.nodes(pair).count() == before {
                        break;
                    }
                }
            }
        }
    }
    eg.rebuild();
    Some(Walk { row, packs })
}

/// One tiled enclosing axis of a multi-accumulator fold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AxisTile {
    /// Enclosing axis (`0` = column/X, `1` = row/Y, or an outer fold axis).
    pub axis: u8,
    /// Number of adjacent steps fused along this axis (`>= 1`).
    pub factor: u32,
}

#[derive(Clone, Debug)]
/// A reduction over the Cartesian product of tiled enclosing axes.
/// Each accumulator corresponds to one point in `∏_a (0..axes[a].factor)`.
pub struct ProductFold {
    pub(crate) fold: Fold,
    pub(crate) lo: u64,
    pub(crate) hi: u64,
    pub(crate) axes: Vec<AxisTile>,
    pub(crate) offsets: Vec<u32>,
}
fn offsets(graph: &FrozenGraph, id: Id, body: Id, depth: u32) -> Option<Vec<u32>> {
    for node in graph.nodes(id) {
        match *node {
            N::At { offset, body: b } if graph.find(b) == graph.find(body) && depth == 1 => {
                return Some(vec![offset]);
            }
            N::Pair([a, b]) if depth > 1 => {
                if let (Some(mut left), Some(right)) = (
                    offsets(graph, a, body, depth / 2),
                    offsets(graph, b, body, depth / 2),
                ) {
                    left.extend(right);
                    return Some(left);
                }
            }
            _ => {}
        }
    }
    None
}

impl Walk {
    pub(crate) fn choose(
        &self,
        problem: super::and_or::Problem<'_>,
        selected: &mut super::optimizer::Optimized,
        optimizer: &super::optimizer::Optimizer,
        lanes: u32,
    ) -> Option<ProductFold> {
        let shape = optimizer.lattice();
        let g = problem.egraph();
        let root = g.find(selected.selection.root());
        let root_is_fold = selected
            .choices
            .get(root.index())
            .and_then(|&idx| idx)
            .and_then(|idx| g.nodes(root).nth(idx))
            .is_some_and(|n| matches!(n, N::Fold { .. }));
        let folded: Option<super::optimizer::Optimized> = (!root_is_fold)
            .then(|| {
                let mut best: Option<(u64, super::optimizer::Optimized)> = None;
                for (tag, node) in g.nodes(root).enumerate() {
                    if !matches!(node, N::Fold { .. }) {
                        continue;
                    }
                    let mut choices = selected.choices.clone();
                    choices[root.index()] = Some(tag);
                    let Ok(selection) = super::extract::Selection::of_map(g, root, &choices) else {
                        continue;
                    };
                    let candidate = super::optimizer::Optimized {
                        choices,
                        selection,
                        cost: selected.cost,
                        extraction: selected.extraction,
                        stats: selected.stats.clone(),
                    };
                    let price = optimizer.product_price(problem, &candidate, lanes, [1, 1]);
                    if best.as_ref().is_none_or(|(b, _)| price < *b) {
                        best = Some((price, candidate));
                    }
                }
                best.map(|(_, cand)| cand)
            })
            .flatten();
        let fold_selected = folded.as_ref().unwrap_or(selected);
        let N::Collect {
            axis: 1,
            children: [col, h],
            ..
        } = *g.nodes(self.row).next().expect("row")
        else {
            unreachable!("row collection")
        };
        let bound = |id| {
            let N::Extent(axis) = *g.nodes(id).next().expect("extent") else {
                unreachable!("symbolic extent")
            };
            shape.extent()[axis as usize]
        };
        let height = bound(h);
        assert_eq!(height, shape.extent()[1]);
        use super::decision::{Site, product};
        let policy = optimizer.extraction();
        let (rows, choices): (Vec<_>, Vec<_>) = g
            .nodes(col)
            .flat_map(|n| {
                let N::Collect {
                    axis: 0,
                    block: col_block,
                    children: [body, w],
                } = *n
                else {
                    unreachable!("column collection")
                };
                let mut per_col = Vec::new();
                let Some(width) = col_block.checked_mul(lanes) else {
                    return per_col;
                };
                let extent = bound(w);
                if !extent.is_multiple_of(width) {
                    return per_col;
                }
                let base_fold = if col_block == 1 {
                    None
                } else {
                    match self.product(g, fold_selected, body, col_block) {
                        Some(p) => Some(p),
                        None => return per_col,
                    }
                };
                let site = Site::Product(col_block);
                let local = policy.evaluator.candidate(g, n);
                let row_candidates: &[u32] = if col_block == 1 { &[1] } else { &[1, 2, 4] };
                for &row_block in row_candidates {
                    if row_block > 1
                        && (!height.is_multiple_of(row_block) || col_block * row_block > 8)
                    {
                        continue;
                    }
                    let reduction = base_fold.as_ref().map(|p| {
                        let mut axes = Vec::new();
                        if row_block > 1 {
                            axes.push(AxisTile {
                                axis: 1,
                                factor: row_block,
                            });
                        }
                        axes.push(AxisTile {
                            axis: 0,
                            factor: col_block,
                        });
                        ProductFold {
                            fold: p.fold,
                            lo: p.lo,
                            hi: p.hi,
                            axes,
                            offsets: p.offsets.clone(),
                        }
                    });
                    let priced_sel = if col_block == 1 {
                        &*selected
                    } else {
                        fold_selected
                    };
                    let price =
                        optimizer.product_price(problem, priced_sel, lanes, [col_block, row_block]);
                    let vectors = col_block * row_block;
                    let input = product::Inputs {
                        work: price as u128 * u128::from(extent) * u128::from(height),
                        startup: price as u128 * u128::from(width * row_block),
                        groups: u128::from((extent / width) * (height / row_block)),
                        vectors: u128::from(vectors),
                    };
                    per_col.push((
                        (
                            site,
                            input.row(),
                            local.row(site, product::COLUMNS, policy.product.row()),
                        ),
                        (vectors, row_block, col_block, reduction),
                    ));
                }
                per_col
            })
            .unzip();
        let winner = policy
            .evaluator
            .schedule(product::COLUMNS, &rows)
            .into_iter()
            .zip(choices)
            .min_by_key(|(score, (vectors, row_block, col_block, _))| {
                (*score, *vectors, *row_block, *col_block)
            })
            .and_then(|(_, (_, _, _, fold))| fold);
        if winner.is_some()
            && let Some(folded) = folded
        {
            *selected = folded;
        }
        winner
    }

    fn product(
        &self,
        g: &FrozenGraph,
        selected: &super::optimizer::Optimized,
        packed: Id,
        block: u32,
    ) -> Option<ProductFold> {
        let map: BTreeMap<_, _> = selected
            .selection
            .picks()
            .map(|(id, tag)| (id, *g.node_for_tag(id, tag).unwrap()))
            .collect();
        let lookup = |id| self.packs.get(&(g.find(id), 0, block)).map(|&v| g.find(v));
        let mut pending = vec![(selected.selection.root(), g.find(packed))];
        let mut seen = BTreeSet::new();
        let mut found: Option<ProductFold> = None;
        while let Some((scalar, tuple)) = pending.pop() {
            if !seen.insert(scalar) {
                continue;
            }
            if lookup(scalar)? != tuple {
                return None;
            }
            let node = g.canonical_node(map[&scalar]);
            if let Some((fold, Bound::Lit(lo), Bound::Lit(hi), init, step)) = node.as_fold() {
                let (product, pi) = g.nodes(tuple).find_map(|p| {
                    let (f, l, h, pi, ps) = p.as_fold()?;
                    if (f, l, h) != (fold, Bound::Lit(lo), Bound::Lit(hi)) {
                        return None;
                    }
                    let offsets = offsets(g, ps, step, block)?;
                    Some((
                        ProductFold {
                            fold,
                            lo,
                            hi,
                            axes: vec![AxisTile {
                                axis: 0,
                                factor: block,
                            }],
                            offsets,
                        },
                        pi,
                    ))
                })?;
                if let Some(existing) = &found {
                    if existing.offsets != product.offsets {
                        return None;
                    }
                } else {
                    found = Some(product);
                }
                if lookup(init) == Some(g.find(pi)) {
                    pending.push((init, g.find(pi)));
                }
            } else if let N::Op { op, children } = node {
                let expected: Vec<_> =
                    children.iter().map(|&v| lookup(v)).collect::<Option<_>>()?;
                let lifted = g.nodes(tuple).find_map(|n| match g.canonical_node(*n) {
                    N::Lift { op: o, children: c } if op == o && c[..] == expected[..] => Some(c),
                    _ => None,
                })?;
                pending.extend(children.iter().copied().zip(lifted.iter().copied()));
            } else if !node.children_slice().is_empty() {
                return None;
            }
        }
        found
    }
}
impl ProductFold {
    /// The component algebra and its common static index interval.
    #[must_use]
    pub fn domain(&self) -> (Fold, u64, u64) {
        (self.fold, self.lo, self.hi)
    }
    /// Tiled enclosing axes in outer-to-inner order.
    #[must_use]
    pub fn axes(&self) -> &[AxisTile] {
        &self.axes
    }
    /// Tile factor along `axis` (`1` when not tiled along that axis).
    #[must_use]
    pub fn axis_factor(&self, axis: u8) -> u32 {
        self.axes
            .iter()
            .find(|t| t.axis == axis)
            .map_or(1, |t| t.factor)
    }
    /// Vector indices in output order relative to the column group.
    #[must_use]
    pub fn offsets(&self) -> &[u32] {
        &self.offsets
    }
}

#[cfg(test)]
mod tests {
    use super::super::RuleSet;
    use super::*;
    use crate::ir::fold::{Binder, Monoid};

    #[derive(Clone, Copy)]
    enum Accumulator {
        Shared,
        Separate,
    }

    fn reductions(hi: u64, acc: Accumulator) -> (Saturation, Id) {
        let mut eg = Saturation::over(RuleSet::products());
        let i = Binder::from_slot(0).unwrap();
        let a0 = Binder::from_slot(1).unwrap();
        let a1 = match acc {
            Accumulator::Shared => a0,
            Accumulator::Separate => Binder::from_slot(2).unwrap(),
        };
        let x = eg.add(N::Var(0));
        let y = eg.add(N::Var(1));
        let init = eg.add(N::constant(0.0));
        let l = eg.add(N::fold(
            Fold::new(i, a0),
            [Bound::Lit(0), Bound::Lit(7)],
            [init, x],
        ));
        let r = eg.add(N::fold(
            Fold::new(i, a1),
            [Bound::Lit(0), Bound::Lit(hi)],
            [init, y],
        ));
        let pair = eg.add(N::Pair([l, r]));
        let rule = eg
            .rules()
            .indices()
            .find(|&i| eg.rules().rule(i).name() == "pair-folds")
            .unwrap();
        let tag = eg.tags(pair).next().unwrap();
        eg.apply_single_rule(rule, pair, tag);
        (eg, pair)
    }
    #[test]
    fn same_domain_derives_reduce_of_a_pair() {
        let (eg, pair) = reductions(7, Accumulator::Shared);
        let (_, _, _, _, step) = eg.nodes(pair).find_map(N::as_fold).expect("product fold");
        let N::Pair([a, b]) = *eg.nodes(step).next().unwrap() else {
            panic!("not a pair")
        };
        assert_eq!(eg.nodes(a).next(), Some(&N::Var(0)));
        assert_eq!(eg.nodes(b).next(), Some(&N::Var(1)));
    }
    #[test]
    fn differing_bounds_or_monoids_keep_separate_loops() {
        for (hi, acc) in [(6, Accumulator::Shared), (7, Accumulator::Separate)] {
            let (eg, pair) = reductions(hi, acc);
            assert!(!eg.nodes(pair).any(|n| n.as_fold().is_some()));
        }
    }
    #[test]
    fn symbolic_collection_extracts_for_the_lattice() {
        use crate::ir::{ExprArena, bounds, OpKind};
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let idx = Binder::from_slot(0).unwrap();
        let i = a.push_var(idx.var());
        let c = a.push_unary(OpKind::Sqrt, i);
        let v = a.push_binary(OpKind::Sub, x, c);
        let f = a.push_monoid_fold((Monoid::SUM, idx), [Bound::Lit(0), Bound::Lit(64)], v);
        let at = |w, h| {
            crate::search::runtime::optimize_columns(
                a.term(f),
                bounds::fixed([w, h]),
                core::num::NonZeroU32::new(4).unwrap(),
            )
            .unwrap()
            .product
        };
        assert!(at(12, 32).is_none());
        // Single row: pure 1-D column product across 4 adjacent vectors.
        assert_eq!(at(64, 1).unwrap().offsets(), [0, 1, 2, 3]);
        // Multi-row: 2-D outer-product tile fuses both rows and columns.
        let tiled = at(64, 32).unwrap();
        assert!(tiled.axis_factor(0) > 1 && tiled.axis_factor(1) > 1);
        // Reuse the frozen product graph and reprice the legal widths.
        use crate::search::egraph::decision::{SearchModel, product};
        let mut policy = SearchModel::default();
        policy.extraction_mut().product = product::Weights {
            vectors: 1,
            ..product::Weights::ZERO
        };
        let repriced =
            crate::search::runtime::RowSearch::new(a.term(f), bounds::fixed([64, 32]))
                .with_search(&policy)
                .extract(core::num::NonZeroU32::new(4))
                .unwrap();
        assert!(
            repriced.product.is_none(),
            "the single-vector alternative is cheapest"
        );
    }
}
