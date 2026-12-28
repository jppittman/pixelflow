//! Local specialization of a single-use graph for origin zero, 64×64.
//! Prove a guard on disjoint dyadic rectangles by outward interval arithmetic.
//! A cut that cannot be proved stays opaque. A proved mask is a relation
//! between the two axes. Factor over GF(2), verify the residual and emit
//! short predicates only. No stored pixel values enter generated code.
use super::boxes::{self, Range, Region};
use super::*;
use pixelflow_ir::Lit;
use pixelflow_search::egraph::native::InsertedWitness;
type Mask = [u64; 64];
const BOX_LIMIT: usize = 512;
type Product = (u64, u64);

fn strip([a, b]: [u8; 2]) -> u64 {
    (u64::MAX << a) & (u64::MAX >> (63 - b))
}
fn toggle(r: &mut Mask, (xs, ys): Product) {
    for (y, row) in r.iter_mut().enumerate() {
        if ys & (1 << y) != 0 {
            *row ^= xs;
        }
    }
}
fn factors(m: Mask) -> Vec<Product> {
    let mut r = m;
    let mut out = vec![];
    while let Some(xs) = r.iter().copied().find(|&x| x != 0) {
        let x = xs.trailing_zeros();
        let ys = r
            .iter()
            .enumerate()
            .fold(0, |a, (y, row)| a | (((row >> x) & 1) << y));
        toggle(&mut r, (xs, ys));
        out.push((xs, ys));
        assert!(out.len() <= 64);
    }
    let mut check = [0; 64];
    for &p in &out {
        toggle(&mut check, p);
    }
    assert_eq!(check, m, "incomplete factorization");
    out
}
fn intervals(mut x: u64) -> Vec<[u8; 2]> {
    let mut parts = vec![];
    while x != 0 {
        let i = x.trailing_zeros();
        let j = i + (x >> i).trailing_ones() - 1;
        let pair = [i as u8, j as u8];
        x ^= strip(pair);
        parts.push(pair);
    }
    parts
}
fn binary(g: &mut EGraph, op: OpKind, x: EClassId, y: EClassId) -> EClassId {
    g.add(ENode::apply(op, &[x, y]))
}
fn predicate(g: &mut EGraph, axis: u8, bits: u64) -> EClassId {
    assert!(bits != 0 && bits != u64::MAX);
    let x = g.add(ENode::Var(axis));
    let mut sum = None;
    for [l, h] in intervals(bits) {
        let low = if l == 0 {
            None
        } else {
            let b = g.add(ENode::constant(f32::from(l)));
            Some(binary(g, OpKind::Ge, x, b))
        };
        let term = if h == 63 {
            low.unwrap()
        } else {
            let b = g.add(ENode::constant(f32::from(h + 1)));
            let upper = binary(g, OpKind::Lt, x, b);
            low.map_or(upper, |lower| binary(g, OpKind::BitAnd, lower, upper))
        };
        sum = Some(sum.map_or(term, |a| binary(g, OpKind::BitOr, a, term)));
    }
    sum.expect("nonempty predicate")
}
fn materialize(g: &mut EGraph, terms: &[Product]) -> EClassId {
    let mut mask = None;
    for &(x, y) in terms {
        let p = match (x, y) {
            (u64::MAX, u64::MAX) => g.add(ENode::Const(Lit::Mask(true))),
            (u64::MAX, _) => predicate(g, 1, y),
            (_, u64::MAX) => predicate(g, 0, x),
            _ => {
                let a = predicate(g, 0, x);
                let b = predicate(g, 1, y);
                binary(g, OpKind::BitAnd, a, b)
            }
        };
        mask = Some(mask.map_or(p, |a| binary(g, OpKind::BitXor, a, p)));
    }
    mask.unwrap_or_else(|| g.add(ENode::Const(Lit::Mask(false))))
}

struct Cut {
    // Child ids are class indices at insertion, before specialized unions.
    order: Vec<(EClassId, ENode)>,
    nodes: Vec<Option<ENode>>,
    axes: Vec<u8>,
    whole: boxes::Facts,
}
impl Cut {
    fn new(seed: &InsertedWitness) -> Self {
        let size = seed.entries.iter().map(|e| e.0.index()).max().unwrap() + 1;
        let mut this = Self {
            order: vec![],
            nodes: vec![None; size],
            axes: vec![0; size],
            whole: vec![None; size],
        };
        for &(id, _, node) in &seed.entries {
            let i = id.index();
            if this.nodes[i].is_some() {
                continue;
            }
            let mut dep = match node {
                ENode::Var(i @ 0..=1) => 1 << i,
                _ => 0,
            };
            for c in node.children_slice() {
                assert!(this.nodes[c.index()].is_some(), "missing source dependency");
                dep |= this.axes[c.index()];
            }
            this.axes[i] = dep;
            this.whole[i] = boxes::enclose(node, Region::FULL, &this.whole, &this.nodes);
            this.nodes[i] = Some(node);
            this.order.push((id, node));
        }
        this
    }
    fn mask(&self, id: EClassId, stats: &mut Report) -> Result<Mask, &'static str> {
        let root = id.index();
        let mut needed = vec![false; self.nodes.len()];
        needed[root] = true;
        let mut cone = Vec::new();
        for &(i, n) in self.order.iter().rev() {
            if needed[i.index()] {
                cone.push((i.index(), n));
                for c in n.children_slice() {
                    needed[c.index()] = true;
                }
            }
        }
        let mut scratch = self.whole.clone();
        let mut stack = vec![Region::FULL];
        let mut rows = [0; 64];
        let mut fuel = BOX_LIMIT;
        while let Some(cell) = stack.pop() {
            if fuel == 0 {
                return Err("box_limit");
            }
            fuel -= 1;
            stats.boxes += 1;
            for &(i, n) in cone.iter().rev() {
                scratch[i] = boxes::enclose(n, cell, &scratch, &self.nodes);
            }
            match scratch[root].and_then(Range::exact) {
                Some(1) => {
                    for y in cell.0[1][0]..=cell.0[1][1] {
                        rows[usize::from(y)] |= strip(cell.0[0]);
                    }
                }
                Some(0) => {}
                Some(_) => panic!("nonboolean guard"),
                None => stack.extend(cell.bisect(self.axes[root]).ok_or("unknown_leaf")?),
            }
        }
        Ok(rows)
    }
    // Keep the bound inside the arm that can affect it. A proof about
    // this lattice can only authorize an equality in this single-use graph.
    fn guarded_limit(&self, g: &mut EGraph, node: ENode) -> Option<EClassId> {
        use OpKind::{If, Max, Min};
        let op @ (Min | Max) = node.op()? else {
            return None;
        };
        let (a, b) = node.binary_operands()?;
        for (bound, branch) in [(a, b), (b, a)] {
            let Some(test) = self.nodes[branch.index()].filter(|n| n.op() == Some(If)) else {
                continue;
            };
            let &[mask, yes, no] = test.children_slice() else {
                unreachable!("If has three operands")
            };
            let identity = |arm: EClassId| {
                let limit = self.whole[bound.index()]?;
                let value = self.whole[arm.index()]?;
                Some(if op == Min {
                    limit.1 <= value.0
                } else {
                    limit.0 >= value.1
                })
            };
            let arms = match (identity(yes), identity(no)) {
                (Some(true), Some(true)) => return Some(bound),
                (Some(true), _) => [bound, binary(g, op, bound, no)],
                (_, Some(true)) => [binary(g, op, bound, yes), bound],
                _ => continue,
            };
            return Some(g.add(ENode::apply(If, &[mask, arms[0], arms[1]])));
        }
        None
    }

    fn alias(&self, n: ENode) -> Option<EClassId> {
        use OpKind::*;
        let c = n.children_slice();
        let val = |i: usize| self.whole[c[i].index()];
        match n.op()? {
            Min if val(0)?.1 <= val(1)?.0 => Some(c[0]),
            Min if val(1)?.1 <= val(0)?.0 => Some(c[1]),
            Max if val(0)?.0 >= val(1)?.1 => Some(c[0]),
            Max if val(1)?.0 >= val(0)?.1 => Some(c[1]),
            Abs if val(0)?.0 >= 0 => Some(c[0]),
            If => match val(0)?.exact()? {
                0 => Some(c[2]),
                1 => Some(c[1]),
                _ => None,
            },
            _ => None,
        }
    }
}
#[derive(Default, Serialize)]
pub(super) struct Report {
    nodes: usize,
    opaque: usize,
    guards: usize,
    boxes: usize,
    ranks: Vec<usize>,
    declines: BTreeMap<&'static str, usize>,
    proofs: Vec<Offer>,
    pub(super) ns: u128,
}
#[derive(Serialize)]
struct Offer {
    class: usize,
    op: String,
    kind: &'static str,
    admitted: bool,
    selected: bool,
    #[serde(skip)]
    target: EClassId,
    #[serde(skip)]
    rhs: ENode,
}
impl Report {
    pub fn applied(&self) -> u64 {
        self.proofs.iter().filter(|o| o.admitted).count() as u64
    }
    pub fn selected(&mut self, g: &EGraph, root: EClassId, choices: &[Option<usize>]) {
        if self.proofs.is_empty() {
            return;
        }
        let live = witness::reachable_under(g, root, choices)
            .into_iter()
            .collect::<BTreeSet<_>>();
        for o in &mut self.proofs {
            let c = g.find(o.target);
            if o.admitted && live.contains(&c) {
                let n = g.nodes(c).nth(choices[c.index()].unwrap()).unwrap();
                o.selected = g.canonical_node(*n) == g.canonical_node(o.rhs);
            }
        }
    }
    fn decline(&mut self, why: &'static str) {
        *self.declines.entry(why).or_default() += 1;
    }
    pub fn specialize(&mut self, g: &mut EGraph, seed: &InsertedWitness) {
        let start = Instant::now();
        let cut = Cut::new(seed);
        self.nodes = cut.order.len();
        for &(id, node) in &cut.order {
            if cut.whole[id.index()].is_none() {
                self.opaque += 1;
            }
            let Some(op) = node.op() else { continue };
            let (kind, other) = if let Some(c) = cut.alias(node) {
                ("range", c)
            } else if let Some(c) = cut.guarded_limit(g, node) {
                ("guarded_limit", c)
            } else if boxes::mask(node)
                || matches!(op, OpKind::BitAnd | OpKind::BitOr)
                    && node
                        .children_slice()
                        .iter()
                        .all(|c| cut.nodes[c.index()].is_some_and(boxes::mask))
            {
                self.guards += 1;
                let m = match cut.mask(id, self) {
                    Ok(m) => m,
                    Err(why) => {
                        self.decline(why);
                        continue;
                    }
                };
                let product = factors(m);
                self.ranks.push(product.len());
                // No sampled truth tables in the output. Bound the offered
                // formula size and let normal extraction price its operations.
                let size = product
                    .iter()
                    .flat_map(|&(x, y)| [x, y])
                    .filter(|&v| v != u64::MAX)
                    .map(|v| intervals(v).len())
                    .sum::<usize>();
                if size > 16 {
                    self.decline("predicate_size");
                    continue;
                }
                ("gf2", materialize(g, &product))
            } else {
                continue;
            };
            let rhs = *g
                .nodes(g.find(other))
                .next()
                .expect("proposal has an implementation");
            let admitted = g.find(id) != g.find(other);
            if admitted {
                g.union(id, other);
            }
            self.proofs.push(Offer {
                class: id.index(),
                op: format!("{op:?}"),
                kind,
                admitted,
                selected: false,
                target: id,
                rhs,
            });
        }
        if self.applied() != 0 {
            g.rebuild();
        }
        self.ns = start.elapsed().as_nanos();
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn restrict_a_limit_to_the_live_arm_only_under_a_lattice_proof() {
        use OpKind::{Ge, If, Max, Min};
        use pixelflow_ir::ExprArena;
        use pixelflow_search::egraph::native::{Vocabulary, insert_with_witness};
        for (op, sentinel, proved) in [(Min, 64., true), (Max, -1., true), (Min, 62., false)] {
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let y = a.push_var(1);
            let six = a.push_const(6.);
            let outside = a.push_const(sentinel);
            let mask = a.push_binary(Ge, x, six);
            let branch = a.push_ternary(If, mask, x, outside);
            let root = a.push_binary(op, y, branch);
            let mut g = EGraph::new();
            let seed = insert_with_witness(a.term(root), &mut g, Vocabulary::Runtime).unwrap();
            let cut = Cut::new(&seed);
            let node = cut.nodes[seed.root.index()].unwrap();
            let alternative = cut.guarded_limit(&mut g, node);
            assert_eq!(alternative.is_some(), proved);
            if let Some(other) = alternative {
                let out = g.nodes(other).next().expect("guarded alternative");
                assert_eq!(out.op(), Some(If));
                assert_eq!(out.children_slice()[2], node.children_slice()[0]);
                assert_eq!(
                    g.nodes(out.children_slice()[1]).next().unwrap().op(),
                    Some(op)
                );
            }
        }
    }

    #[test]
    fn pivot_cancels_overlapping_rectangles() {
        let mut mask = [0; 64];
        toggle(&mut mask, (0x35, 0x47));
        toggle(&mut mask, (0x16, 0x39));
        assert_eq!(factors(mask).len(), 2);
        assert_eq!(factors([0; 64]).len(), 0);
        assert_eq!(factors([u64::MAX; 64]), vec![(u64::MAX, u64::MAX)]);
        for x in [0, 1, 11, 1 << 63, u64::MAX, 0xaaaaaaaaffff0000] {
            assert_eq!(intervals(x).into_iter().map(strip).fold(0, |a, b| a | b), x);
        }
    }
}
