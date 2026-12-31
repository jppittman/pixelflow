//! A join between two products of unary gates. Keep their operand
//! relations factored. A right product contributes the product of its
//! two occurrence counts, in member and then port order.
use super::*;
use rustc_hash::{FxHashMap, FxHashSet};

struct Product {
    gate: Gate,
    operands: [Gate; 2],
}
impl Product {
    fn lower(side: &Side, i: usize) -> Self {
        let Column::Gate(_, p) = &side.cols[i] else {
            unreachable!()
        };
        let &[a, b] = p.as_slice() else {
            panic!("expected a binary product")
        };
        let operands = [a, b].map(|slot| {
            let Column::Gate(_, p) = &side.cols[slot] else {
                panic!("expected unary gate")
            };
            assert_eq!(p.len(), 1);
            assert!(matches!(side.cols[p[0]], Column::Input(_)));
            Gate::read(side, slot)
        });
        Self {
            gate: Gate::read(side, i),
            operands,
        }
    }
    fn rows<'g>(
        &self,
        g: &'g EGraph,
        c: EClassId,
    ) -> impl Iterator<Item = (u128, usize, [EClassId; 2])> + 'g + use<'g> {
        let [x, y] = self.operands;
        self.gate.members(g, c).flat_map(move |(i, p)| {
            (0..2).filter_map(move |j| {
                let [a, b] = [p[j], p[j ^ 1]];
                (g.may_hold(a, x.op) && g.may_hold(b, y.op)).then_some((i, j, [a, b]))
            })
        })
    }
    /// For an existence test, equivalent squares contribute the same
    /// arguments. Intersect both product relations before opening either
    /// unary relation. A single side can have thousands of duplicate gates.
    fn squares(&self, g: &EGraph, c: EClassId) -> FxHashSet<EClassId> {
        self.gate
            .members(g, c)
            .filter_map(|(_, p)| {
                let a = g.find(p[0]);
                (a == g.find(p[1]) && g.may_hold(a, self.operands[0].op)).then_some(a)
            })
            .collect()
    }
}

pub(super) struct Pattern([Product; 2]);

impl Pattern {
    pub(super) fn lower(side: &Side, slots: [usize; 2]) -> Self {
        Self(slots.map(|i| Product::lower(side, i)))
    }

    pub(super) fn select(&self, eval: Evaluation<'_>, ids: &[EClassId]) -> Option<Choice> {
        let Evaluation {
            schema: s,
            graph: g,
            order,
        } = eval;
        let [l, r] = &self.0;
        if !g.may_hold(ids[0], l.gate.op) || !g.may_hold(ids[1], r.gate.op) {
            return None;
        }
        if s.ports.fixed == [0, 0, 0, 0] {
            // A constant output needs only a witness. Each square must
            // itself read one producer twice before checking its angle.
            for swap in 0..=1 {
                let left = l.squares(g, ids[swap]);
                if left.is_empty() {
                    continue;
                }
                let right = r.squares(g, ids[swap ^ 1]);
                if right.is_empty() {
                    continue;
                }
                let other: FxHashSet<_> = right
                    .into_iter()
                    .flat_map(|x| r.operands[0].members(g, x).map(|(_, a)| g.find(a[0])))
                    .collect();
                if other.is_empty() {
                    continue;
                }
                if let Some(a) = left
                    .into_iter()
                    .flat_map(|x| l.operands[0].members(g, x).map(|(_, a)| g.find(a[0])))
                    .find(|a| other.contains(a))
                {
                    let row = if swap == 0 {
                        ordered()
                    } else {
                        Inputs {
                            swap_root: 1,
                            ..Inputs::default()
                        }
                    };
                    return s.offer(g, row, &[a; 4]);
                }
            }
            return None;
        }
        assert_eq!(
            s.ports.fixed,
            [0, 1, 0, 1],
            "unsupported product projection"
        );
        let mut left = l.rows(g, ids[0]).peekable();
        left.peek()?;
        // One sparse map per canonical right input and unary operator.
        // Do not generate the cartesian product of all possible angles.
        let mut counts = FxHashMap::default();
        let mut rows = Vec::new();
        for (i, swap, args) in r.rows(g, ids[1]) {
            let keys = std::array::from_fn::<_, 2, _>(|j| {
                let gate = r.operands[j];
                let key = (g.find(args[j]), gate.op);
                counts.entry(key).or_insert_with(|| {
                    let mut n = FxHashMap::default();
                    for (_, a) in gate.members(g, args[j]) {
                        *n.entry(g.find(a[0])).or_insert(0usize) += 1;
                    }
                    n
                });
                key
            });
            if keys.iter().all(|k| !counts[k].is_empty()) {
                rows.push((i, swap, keys));
            }
        }
        if rows.is_empty() {
            return None;
        }
        // Semijoin before expanding the two axes. A producer missing
        // on either right port cannot take part in any binding. Scan
        // each unary class once, preserving repeated uses and order.
        let mut firsts = FxHashMap::<_, Vec<_>>::default();
        let mut seconds = FxHashSet::default();
        for &(member, swap, [x, y]) in &rows {
            seconds.extend(counts[&y].keys().copied());
            for (&a, &n) in &counts[&x] {
                firsts
                    .entry(a)
                    .or_default()
                    .push((member, swap, n, &counts[&y]));
            }
        }
        let mut axes = FxHashMap::default();
        let mut products = Vec::new();
        for (i, swap, args) in left {
            let keys = std::array::from_fn::<_, 2, _>(|j| {
                let op = l.operands[j];
                let key = (g.find(args[j]), j);
                axes.entry(key).or_insert_with(|| {
                    op.members(g, args[j])
                        .map(|(_, a)| g.find(a[0]))
                        .filter(|a| {
                            if j == 0 {
                                firsts.contains_key(a)
                            } else {
                                seconds.contains(a)
                            }
                        })
                        .collect::<Vec<_>>()
                });
                key
            });
            if keys.iter().all(|k| !axes[k].is_empty()) {
                products.push((i, swap, keys));
            }
        }
        let axes = &axes;
        let angles = products.into_iter().flat_map(|(i, swap, [x, y])| {
            axes[&x]
                .iter()
                .flat_map(move |&a| axes[&y].iter().map(move |&b| (i, swap, a, b)))
        });
        let choices = angles.flat_map(|(left_member, sl, a, b)| {
            firsts[&a]
                .iter()
                .flat_map(move |&(right_member, sr, n, other)| {
                    let n = other.get(&b).map_or(0, |r| {
                        n.checked_mul(*r).expect("angle multiplicity overflow")
                    });
                    let row = Inputs {
                        left_member,
                        right_member,
                        ordered: u128::from(sl == 0 && sr == 0),
                        swap_left: u128::from(sl == 1 && sr == 0),
                        swap_right: u128::from(sl == 0 && sr == 1),
                        swap_both: u128::from(sl == 1 && sr == 1),
                        ..Inputs::default()
                    };
                    std::iter::repeat_n(row, n)
                        .map(move |row| (row, s.production_action(&[a, b, a, b])))
                })
        });
        order.select_row(g, choices)
    }
}
