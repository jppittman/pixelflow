//! Boolean interpretation of IR terms. A wire is live exactly when two
//! cofactors differ. Interning makes that comparison an identity test.
use crate::ir::dag::{Builder, Id};
use crate::ir::{
    BitMatrix, ExprData, Lit, Node, OpKind as O,
    library::{self, Terms},
    variance::Residual,
};
use alloc::collections::{BTreeMap, BTreeSet};

/// Three innermost variables fit in one byte. The subset transform maps
/// truth values to coefficients of the multilinear Boolean polynomial.
/// Column j contributes to every superset of j. A derivative is nonzero
/// exactly when a monomial containing that variable survives.
const PLANES: [u8; 3] = [0xaa, 0xcc, 0xf0];
fn subset_columns() -> [u8; 8] {
    core::array::from_fn(|j| (0..8).filter(|i| i & j == j).fold(0u8, |m, i| m | (1 << i)))
}

fn byte_support(bits: u8) -> u8 {
    static TABLE: std::sync::OnceLock<[u8; 256]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let [a, b] = BitMatrix::pack(subset_columns()).map(|w| Lit::Int(w as i32));
        let mut table = [0; 256];
        for (i, chunk) in table.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let inputs = Lit::Int(i32::from_le_bytes(core::array::from_fn(|j| {
                (i * 4 + j) as u8
            })));
            let Some(Lit::Int(coefficients)) = O::BitMatXor.eval_ternary(a, b, inputs) else {
                panic!("BitMatXor rejected integer truth tables")
            };
            for (out, c) in chunk.iter_mut().zip(coefficients.to_le_bytes()) {
                *out = PLANES
                    .iter()
                    .enumerate()
                    .fold(0, |mask, (k, p)| mask | (u8::from(c & p != 0) << k));
            }
        }
        table
    })[bits as usize]
}

pub(crate) type Function = usize;
pub(crate) const TRUE: Function = 255;
#[derive(Default)]
pub(crate) struct Diagram {
    nodes: Vec<(usize, [Function; 2])>,
    unique: BTreeMap<(usize, [Function; 2]), Function>,
    memo: BTreeMap<(O, [Function; 2]), Function>,
}

impl Diagram {
    pub(crate) fn variable(&mut self, i: usize) -> Function {
        self.branch(i, [0, TRUE])
    }

    pub(crate) fn branch(&mut self, i: usize, arms: [Function; 2]) -> Function {
        let [lo, hi] = arms;
        if lo == hi {
            return lo;
        }
        if i < PLANES.len() {
            assert!(lo <= TRUE && hi <= TRUE);
            let p = usize::from(PLANES[i]);
            return lo & !p | hi & p;
        }
        *self.unique.entry((i, arms)).or_insert_with(|| {
            self.nodes.push((i, arms));
            TRUE + self.nodes.len()
        })
    }
    pub(crate) fn split(&self, f: Function) -> Option<(usize, [Function; 2])> {
        if f > TRUE {
            return Some(self.nodes[f - 256]);
        }
        let support = byte_support(f as u8);
        if support == 0 {
            return None;
        }
        let i = support.ilog2() as usize;
        let p = usize::from(PLANES[i]);
        let (a, b) = (f & !p, f & p);
        Some((i, [a | a << (1 << i), b | b >> (1 << i)]))
    }
    pub(crate) fn at(&self, f: Function, i: usize) -> [Function; 2] {
        match self.split(f) {
            Some((j, pair)) if i == j => pair,
            _ => [f, f],
        }
    }
    /// Reachable decisions in child-first order, including terminals.
    pub(crate) fn order(&self, root: Function) -> Vec<Function> {
        let mut seen = BTreeSet::new();
        let mut stack = vec![(root, false)];
        let mut order = Vec::new();
        while let Some((f, done)) = stack.pop() {
            if done {
                order.push(f);
            } else if seen.insert(f) {
                stack.push((f, true));
                if let Some((_, [a, b])) = self.split(f) {
                    stack.extend([(b, false), (a, false)]);
                }
            }
        }
        order
    }
    /// Each reachable decision witnesses a nonzero Boolean derivative
    /// under its prefix. Reduction has removed all equal cofactors.
    pub(crate) fn support(&self, f: Function) -> BTreeSet<usize> {
        self.order(f)
            .into_iter()
            .filter_map(|v| self.split(v).map(|(i, _)| i))
            .collect()
    }
    fn apply(&mut self, op: O, args: [Function; 2]) -> Function {
        self.try_apply(op, args, usize::MAX)
            .expect("decision table exceeds address space")
    }

    fn try_apply(&mut self, op: O, args: [Function; 2], limit: usize) -> Option<Function> {
        let mut stack = vec![args];
        while let Some([a, b]) = stack.pop() {
            let key = (op, [a, b]);
            if self.memo.contains_key(&key) {
                continue;
            }
            if self.memo.len() >= limit {
                return None;
            }
            let value = if a == b {
                if op == O::BitXor { 0 } else { a }
            } else if a == 0 || b == 0 {
                match op {
                    O::BitAnd => 0,
                    O::BitOr | O::BitXor => a.max(b),
                    _ => unreachable!("non-Boolean operator"),
                }
            } else if a <= TRUE && b <= TRUE {
                match op {
                    O::BitAnd => a & b,
                    O::BitOr => a | b,
                    O::BitXor => a ^ b,
                    _ => unreachable!("non-Boolean operator"),
                }
            } else {
                let i = [a, b]
                    .into_iter()
                    .filter_map(|f| self.split(f).map(|x| x.0))
                    .max()
                    .expect("missing decision");
                let [l, r] = self.at(a, i);
                let [x, y] = self.at(b, i);
                let (Some(&lo), Some(&hi)) =
                    (self.memo.get(&(op, [l, x])), self.memo.get(&(op, [r, y])))
                else {
                    stack.extend([[a, b], [r, y], [l, x]]);
                    continue;
                };
                self.branch(i, [lo, hi])
            };
            self.memo.insert(key, value);
        }
        Some(self.memo[&(op, args)])
    }

    fn try_select(&mut self, [p, a, b]: [Function; 3], limit: usize) -> Option<Function> {
        let delta = self.try_apply(O::BitXor, [a, b], limit)?;
        let masked = self.try_apply(O::BitAnd, [p, delta], limit)?;
        self.try_apply(O::BitXor, [b, masked], limit)
    }

    /// A symbolic class code for joint readers. Lower slots are bound.
    /// Equal observations share a wire regardless of how many completions
    /// of the free inputs lead to it.
    pub(crate) fn quotient(&mut self, outputs: &[Function], bound: usize) -> BTreeSet<Function> {
        let mut seen = BTreeSet::new();
        let mut code = BTreeSet::new();
        let mut todo = outputs.to_vec();
        while let Some(f) = todo.pop() {
            if seen.insert(f)
                && let Some((i, arms)) = self.split(f)
            {
                if i < bound {
                    let inverse = self.binary(O::BitXor, [f, TRUE]);
                    code.insert(f.min(inverse));
                } else {
                    todo.extend(arms);
                }
            }
        }
        code
    }

    pub(crate) fn difference(&mut self, f: Function, wire: usize) -> Function {
        let mut diff = BTreeMap::new();
        for v in self.order(f) {
            let value = match self.split(v) {
                Some((i, arms)) if i == wire => self.apply(O::BitXor, arms),
                Some((i, [a, b])) if i > wire => self.branch(i, [diff[&a], diff[&b]]),
                _ => 0,
            };
            diff.insert(v, value);
        }
        diff[&f]
    }
}

impl library::sealed::Sealed for Diagram {}
impl Terms for Diagram {
    type Term = Function;
    fn constant(&mut self, value: f32) -> Function {
        match value {
            0.0 => 0,
            1.0 => TRUE,
            _ => panic!("expected Boolean literal, got {value}"),
        }
    }
    fn unary(&mut self, op: O, _: Function) -> Function {
        panic!("no Boolean interpretation of {op:?}")
    }
    fn binary(&mut self, op: O, [a, b]: [Function; 2]) -> Function {
        match op {
            O::Dwrt => self.difference(
                a,
                match b {
                    0 => 0,
                    TRUE => 1,
                    _ => panic!("invalid derivative axis"),
                },
            ),
            O::BitAnd | O::BitOr | O::BitXor => self.apply(op, [a, b]),
            _ => panic!("no Boolean interpretation of {op:?}"),
        }
    }
    fn ternary(&mut self, op: O, [p, a, b]: [Function; 3]) -> Function {
        assert_eq!(op, O::If);
        self.try_select([p, a, b], usize::MAX)
            .expect("decision table exceeds address space")
    }
}
#[derive(Clone, Copy)]
pub(crate) enum Step<I> {
    Port,
    Literal(i32),
    Binary(O, [I; 2]),
    Select([I; 3]),
}
pub(crate) type Circuit<I> = Residual<Vec<(I, Step<I>)>, I>;

impl<I: Copy + Ord> Circuit<I> {
    pub(crate) fn read(root: I, mut step: impl FnMut(I) -> Option<Step<I>>) -> Option<Self> {
        let mut state = BTreeMap::new();
        // First use puts the two operands of each independent product
        // together. Sorting by arena ID can put an entire table before
        // the other and require exponentially many partial products.
        let mut key = Vec::new();
        let mut source = Vec::new();
        let mut stack = vec![(root, None)];
        while let Some((id, emit)) = stack.pop() {
            if let Some(op) = emit {
                state.insert(id, true);
                source.push((id, op));
                continue;
            }
            match state.get(&id) {
                Some(true) => continue,
                Some(false) => return None, // cyclic e-class
                None => {}
            }
            let op = step(id)?;
            if matches!(op, Step::Port) {
                key.push(id);
                state.insert(id, true);
                continue;
            }
            state.insert(id, false);
            stack.push((id, Some(op)));
            let children: &[I] = match &op {
                Step::Binary(_, args) => args,
                Step::Select(args) => args,
                Step::Literal(_) => &[],
                Step::Port => unreachable!(),
            };
            stack.extend(children.iter().rev().map(|&c| (c, None)));
        }
        // Permuting the packed truth byte cannot grow the diagram.
        // Give those columns a canonical order across equivalent readers.
        let packed = key.len().min(PLANES.len());
        key[..packed].sort_unstable();
        Some(Residual { source, root, key })
    }

    /// A proof may expand exponentially on a poor variable order. Admit
    /// work proportional to the reader, with room for one truth byte's
    /// worth of functions. On refusal keep the structural product. No
    /// partially evaluated function can be mistaken for a proof.
    pub(crate) fn evaluate(
        &self,
        d: &mut Diagram,
        slots: impl Iterator<Item = usize>,
    ) -> Option<Function> {
        let limit = d
            .memo
            .len()
            .saturating_add(256)
            .saturating_add(self.source.len().saturating_mul(16));
        let mut v: BTreeMap<_, _> = self
            .key
            .iter()
            .copied()
            .zip(slots.map(|i| d.variable(i)))
            .collect();
        assert_eq!(v.len(), self.key.len(), "missing circuit input");
        for &(id, step) in &self.source {
            let value = match step {
                Step::Literal(0) => 0,
                Step::Literal(-1) => TRUE,
                Step::Literal(other) => panic!("nonuniform bit pattern {other} must remain a port"),
                Step::Binary(op, args) => d.try_apply(op, args.map(|id| v[&id]), limit)?,
                Step::Select(args) => d.try_select(args.map(|id| v[&id]), limit)?,
                Step::Port => unreachable!("port in residual body"),
            };
            v.insert(id, value);
        }
        Some(v[&self.root])
    }
    pub(crate) fn diagram(&self) -> Option<(Diagram, Function)> {
        let mut d = Diagram::default();
        let f = self.evaluate(&mut d, 0..self.key.len())?;
        Some((d, f))
    }
}

pub(crate) fn predicates(root: Node<'_, ExprData>) -> Option<Circuit<Node<'_, ExprData>>> {
    Circuit::read(root, |n| {
        Some(match (n.get(), &*n.kids()) {
            (ExprData::Const(Lit::Mask(v)), _) => Step::Literal(-i32::from(*v)),
            (ExprData::Op(op @ (O::BitAnd | O::BitOr | O::BitXor)), &[a, b]) => {
                Step::Binary(*op, [a, b])
            }
            (ExprData::Op(O::If), &[p, a, b]) => Step::Select([p, a, b]),
            _ => Step::Port,
        })
    })
}

fn comparison(n: Node<'_, ExprData>) -> bool {
    matches!(
        n.get(),
        ExprData::Op(
            O::Lt
                | O::Le
                | O::Gt
                | O::Ge
                | O::Eq
                | O::Ne
                | O::AbsLt
                | O::AbsLe
                | O::AbsGt
                | O::AbsGe
        )
    )
}

// Compare symbolic cofactors without expanding the arithmetic DAG or
// evaluating any floating point operation. The same predicate can occur
// under an arbitrary chain of operations, with arbitrary fan-out.
fn agree<'a>(guard: Node<'a, ExprData>, arms: [Node<'a, ExprData>; 2], side: usize) -> bool {
    let restrict = |mut n: Node<'a, ExprData>| {
        while matches!(n.get(), ExprData::Op(O::If)) && n.kids()[0] == guard {
            n = n.kids()[side + 1];
        }
        n
    };
    let mut pending = vec![arms];
    let mut seen = BTreeSet::new();
    while let Some(pair) = pending.pop() {
        let [a, b] = pair.map(restrict);
        if a == b || !seen.insert([a.index(), b.index()]) {
            continue;
        }
        let (ExprData::Op(x), ExprData::Op(y)) = (a.get(), b.get()) else {
            return false;
        };
        if *x == O::Dwrt || x != y || a.child_count() != b.child_count() {
            return false;
        }
        pending.extend(a.children().zip(b.children()).map(|(x, y)| [x, y]));
    }
    true
}

impl super::At<'_> {
    /// Compose a bitwise reader on the identities of its producers. Keep
    /// the structural residual when its scalar sort cannot be proved.
    pub(super) fn reduce(arena: &mut Builder<ExprData>, op: O, children: &[Id]) -> Option<Id> {
        let pending = match (op, children) {
            (O::BitAnd | O::BitOr | O::BitXor, &[a, b]) => {
                Step::Binary(op, [a, b].map(|id| Some(id.index())))
            }
            (O::If, &[p, a, b]) => Step::Select([p, a, b].map(|id| Some(id.index()))),
            _ => return None,
        };
        // Literal-only expressions belong to the constant folder.
        if children
            .iter()
            .all(|id| matches!(arena.dag().get(id.index()).get(), ExprData::Const(_)))
        {
            return None;
        }
        // Whole-arm restriction requires a true mask. Equality of the
        // arms themselves is valid even for a bitwise blend.
        if let (O::If, &[p, a, b]) = (op, children) {
            if a == b {
                return Some(a);
            }
            let [guard, yes, no] = [p, a, b].map(|id| arena.dag().get(id.index()));
            if comparison(guard) {
                // If the two branches agree where the first is selected,
                // the second is an unconditional representative (and vice versa).
                if agree(guard, [yes, no], 0) {
                    return Some(b);
                }
                if agree(guard, [yes, no], 1) {
                    return Some(a);
                }
            }
        }
        // None names the pending gate. No unreachable node is interned.
        // Replacing a wire must preserve its ABI sort. Mixed cones and
        // opaque sorts keep their structural residual.
        let mut word = match op {
            O::BitXor => Some(true),
            O::If => Some(false),
            _ => None,
        };
        let cut = Circuit::read(None, |id: Option<u32>| {
            let Some(id) = id else {
                return Some(pending);
            };
            let n = arena.dag().get(id);
            let (is_word, step) = match (n.get(), &*n.kids()) {
                (ExprData::Const(Lit::Mask(v)), _) => (false, Step::Literal(-i32::from(*v))),
                (ExprData::Const(Lit::Int(v @ (-1 | 0))), _) => (true, Step::Literal(*v)),
                (ExprData::Const(Lit::Int(_)) | ExprData::Op(O::Bits | O::TruncToInt), _) => {
                    (true, Step::Port)
                }
                _ if comparison(n) => (false, Step::Port),
                (ExprData::Op(O::If), &[p, a, b]) => {
                    (false, Step::Select([p, a, b].map(|c| Some(c.index()))))
                }
                (ExprData::Op(gate @ (O::BitAnd | O::BitOr | O::BitXor)), &[a, b]) => {
                    let step = Step::Binary(*gate, [a, b].map(|c| Some(c.index())));
                    if *gate != O::BitXor {
                        return Some(step);
                    }
                    (true, step)
                }
                _ => return None,
            };
            (*word.get_or_insert(is_word) == is_word).then_some(step)
        })?;
        let (d, bits) = cut.diagram()?;
        let live = d.support(bits);
        if live.is_empty() {
            return Some(arena.intern(
                ExprData::Const(if word.expect("a finite residual needs a typed leaf") {
                    Lit::Int(-i32::from(bits != 0))
                } else {
                    Lit::Mask(bits != 0)
                }),
                &[],
            ));
        }
        // Keep instruction-selection opportunities such as XOR with
        // an immediate when every producer is still needed.
        if live.len() == cut.key.len() {
            return None;
        }
        let first = *live.first().expect("nonconstant function has a port");
        let representative = cut.key[first].expect("a port must precede its reader");
        if d.split(bits) == Some((first, [0, TRUE])) {
            return Some(Id::from_index(representative));
        }
        // A dead port may take any value. Reuse a live port of the same
        // sort so neither emission nor costing needs to special-case it.
        let mut mapped = BTreeMap::new();
        for (i, &port) in cut.key.iter().enumerate() {
            mapped.insert(
                port,
                Id::from_index(if !live.contains(&i) {
                    representative
                } else {
                    port.expect("missing producer")
                }),
            );
        }
        for (id, gate) in cut.source {
            let value = match gate {
                Step::Literal(_) => Id::from_index(id.expect("pending gate cannot be a literal")),
                Step::Binary(g, [a, b]) => arena.intern(ExprData::Op(g), &[mapped[&a], mapped[&b]]),
                Step::Select(args) => arena.intern(ExprData::Op(O::If), &args.map(|a| mapped[&a])),
                Step::Port => unreachable!("port in residual body"),
            };
            mapped.insert(id, value);
        }
        Some(mapped[&None])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn support_matches_changing_one_input_on_every_truth_table() {
        for table in 0..=u8::MAX {
            let value = |assignment: u8| table >> assignment & 1 != 0;
            for i in 0..PLANES.len() {
                let varies = (0..8).any(|a| value(a) != value(a ^ (1 << i)));
                assert_eq!(byte_support(table) & (1 << i) != 0, varies);
            }
        }
    }
}
