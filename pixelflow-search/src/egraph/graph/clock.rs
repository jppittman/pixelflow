//! The frozen rank is XOR over the active key columns of qᵀ A_b, for
//! each of four bits b. The two factorizations pack the same nibbles.
//! A separate compiler may prepare the table, but all scoring uses the
//! current graph and existing proposals through the native runner.
use super::super::rules::{RuleId, RuleSet};
use super::{EGraph, ENode};
#[cfg(test)]
use crate::contraction::rows;
use crate::contraction::rows::Plan;
use crate::math::laws::LAWS;
use pixelflow_ir::{
    arena::{BufferDecl, BufferIdentity},
    contraction::PackedRows,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::OnceLock,
};

const STEPS: &str = include_str!("clock.weights");
const PLANES: usize = 4;
const ROWS: usize = 8;
const PATTERNS: usize = 1 << (ROWS - 1);
const PER_WORD: usize = 32 / PLANES;

/// The frozen rewrite selector, prepared once for the host doing the search.
/// Layout affects storage and addressing only. It is outside the graph cache key.
#[derive(Debug, Clone)]
pub struct RankTable {
    query: [usize; 129],
    query_stride: usize,
    key: Vec<u16>,
    scores: Vec<u32>,
}

fn coordinates() -> impl Iterator<Item = [usize; 3]> {
    STEPS.lines().map(|s| {
        let mut fields = s.split_ascii_whitespace();
        let [b, r, c] = std::array::from_fn(|_| {
            fields
                .next()
                .expect("missing coordinate")
                .parse::<usize>()
                .expect("invalid split-field coefficient")
        });
        assert!(
            fields.next().is_none() && b < PLANES && r < 129 && c < 1 << 21,
            "invalid split-field coordinate {s}"
        );
        [b, r, c]
    })
}

/// Row i of the left operand holds four bytes. The corresponding byte
/// of each right operand column only contributes to its own score bit.
fn shape(left: &[u32], columns: usize) -> (PackedRows, f64) {
    let decl = |height: usize, width: usize| BufferDecl {
        id: BufferIdentity::mint(),
        width: width.try_into().expect("packed width overflow"),
        height: height.try_into().expect("packed height overflow"),
    };
    let product = PackedRows::new(decl(left.len(), 1), decl(32, columns.div_ceil(PER_WORD)))
        .expect("invalid rank table product");
    let ones: u32 = left.iter().map(|word| word.count_ones()).sum();
    (product, f64::from(ones) / (32 * left.len()) as f64)
}

impl RankTable {
    /// Price the two legal orientations with their actual left densities.
    /// Construct and execute the right operand only for the winning plan.
    #[must_use]
    pub fn schedule(
        choose: impl FnOnce([(PackedRows, f64); 2]) -> Plan,
        run: impl FnOnce(Plan, [&[u32]; 2], &mut [u32]),
    ) -> Self {
        let coords: Vec<_> = coordinates().collect();
        assert_eq!(coords.len(), 60, "truncated split-field checkpoint");
        let rows: BTreeSet<_> = coords.iter().map(|&[_, r, _]| r).collect();
        assert!(
            rows.len() == ROWS && rows.contains(&0),
            "expected one bias and seven query bits"
        );
        let mut query = [0usize; 129];
        for (i, r) in rows.into_iter().skip(1).enumerate() {
            query[r] = 1 << i;
        }
        let mut keys = BTreeMap::<usize, u32>::new();
        for [b, r, c] in coords {
            let bit = if r == 0 {
                0
            } else {
                1 + query[r].trailing_zeros() as usize
            };
            *keys.entry(c).or_default() ^= 1 << (b * ROWS + bit);
        }
        keys.retain(|_, w| *w != 0);
        let weights: Vec<_> = keys.values().copied().collect();
        let queries: [u32; PATTERNS] =
            std::array::from_fn(|q| u32::from_le_bytes([1 | ((q as u8) << 1); PLANES]));
        let by_key = shape(&weights, queries.len());
        let by_query = shape(&queries, weights.len());
        let plan = choose([by_key, by_query]);
        let [m, k, n] = plan.product().dimensions();
        let width = n / 32;
        let stride = n / PLANES;
        let (left, columns, query_stride, key_stride) = if plan.product() == by_key.0 {
            (&weights[..], &queries[..], 1, stride)
        } else {
            assert_eq!(
                plan.product(),
                by_query.0,
                "plan is for a different product"
            );
            (&queries[..], &weights[..], stride, 1)
        };
        let mut right = vec![0; k * width];
        for (c, &word) in columns.iter().enumerate() {
            for r in 0..k {
                let bit = (c % PER_WORD) * PLANES + r / ROWS;
                right[r * width + c / PER_WORD] |= ((word >> r) & 1) << bit;
            }
        }
        let mut scores = vec![0; m * width];
        run(plan, [left, &right], &mut scores);
        let mut key = vec![u16::MAX; keys.last_key_value().expect("empty checkpoint").0 + 1];
        for (i, c) in keys.into_keys().enumerate() {
            key[c] = (i * key_stride)
                .try_into()
                .expect("rank table offset overflow");
            assert_ne!(key[c], u16::MAX, "rank offset collides with absent column");
        }
        Self {
            query,
            query_stride,
            key,
            scores,
        }
    }

    /// Control for isolating the effect of scores. Keep the exact layout,
    /// clock, batch width, legality checks, and schedule for tied proposals.
    #[must_use]
    pub fn neutral(&self) -> Self {
        let mut zero = self.clone();
        zero.scores.fill(0);
        zero
    }

    #[cfg(test)]
    pub(super) fn portable() -> Self {
        Self::schedule(
            |choices| {
                choices
                    .map(|(p, _)| rows::select(p))
                    .into_iter()
                    .min_by(|a, b| a.score().total_cmp(&b.score()))
                    .expect("two orientations")
            },
            reference,
        )
    }

    /// Bind the stored vocabulary to this runner before scoring any matches.
    /// Positions in a particular rule set may differ from checkpoint columns.
    pub(crate) fn checked<'a>(rules: &RuleSet, table: &'a Self) -> Checked<'a> {
        let columns = bind(rules);
        if std::env::var_os("PF_PATH_AUDIT").is_some() {
            eprintln!(
                "CLOCK_USE host {} {} unfitted_rules={}",
                table.query_stride,
                table.scores.len(),
                columns.iter().filter(|&&c| usize::from(c) > FULL).count()
            );
        }
        Checked { table, columns }
    }

    fn project(&self, step: usize, remaining_after: usize) -> usize {
        let mut q = 0;
        for (base, mut n) in [(1, step), (65, remaining_after)] {
            while n != 0 {
                q ^= self.query[base + n.trailing_zeros() as usize];
                n &= n - 1;
            }
        }
        q * self.query_stride
    }

    /// Unit response on one fitted key, independent of the application clock.
    #[cfg(test)]
    pub(crate) fn test_column(key: usize) -> Self {
        let mut table = Self::portable();
        let offset = table.key[key];
        assert_ne!(offset, u16::MAX, "not a fitted clock column: {key}");
        table.scores.fill(0);
        for pattern in 0..PATTERNS {
            let slot = pattern * table.query_stride + usize::from(offset);
            table.scores[slot / PER_WORD] |= 1 << ((slot % PER_WORD) * PLANES);
        }
        table
    }

    fn column(&self, q: usize, key: u64) -> u64 {
        // Unfitted columns have zero coefficient, including gaps in the fit.
        let Some(&offset) = self.key.get(usize::try_from(key).expect("column overflow")) else {
            return 0;
        };
        if offset == u16::MAX {
            return 0;
        }
        let i = q + usize::from(offset);
        u64::from((self.scores[i / PER_WORD] >> ((i % PER_WORD) * PLANES)) & 15)
    }
}

// The checkpoint's macro, fold, optional select and product columns retain
// their labels. Additional laws have unfitted columns and still score through
// the shared ordered operand paths.
const MACRO: usize = super::super::rule_order::NUMERIC_FIRST_ORDER.len();
const RUNTIME: usize = 68;
const FULL: usize = 69;
const PRODUCT: usize = FULL + 1;
const EXTRA_RULES: &[&str] = super::super::rule_order::EXTRA_RULES;
const RUNTIME_EXTRA_RULES: &[&str] = super::super::rule_order::RUNTIME_EXTRA_RULES;
/// Where the runtime tier's own unfitted columns start.
const RUNTIME_EXTRA: usize = PRODUCT + LAWS.len() + EXTRA_RULES.len();
const COLUMNS: usize = RUNTIME_EXTRA + RUNTIME_EXTRA_RULES.len();

fn names() -> impl Iterator<Item = &'static str> {
    LABELS
        .lines()
        .chain(["pair-folds"])
        .chain(LAWS.iter().map(|law| law.name))
        .chain(EXTRA_RULES.iter().copied())
        .chain(RUNTIME_EXTRA_RULES.iter().copied())
}
const LABELS: &str = super::super::rule_order::FITTED_LABELS;

#[derive(Clone, Copy)]
pub(crate) struct Checked<'a> {
    table: &'a RankTable,
    columns: [u8; COLUMNS],
}

fn bind(rules: &RuleSet) -> [u8; COLUMNS] {
    static REGISTRY: OnceLock<BTreeMap<RuleId, u8>> = OnceLock::new();
    let registry = REGISTRY.get_or_init(|| {
        assert_eq!(LABELS.lines().count(), FULL, "truncated clock vocabulary");
        assert_eq!(LABELS.lines().last(), Some("select-implementation"));
        let mut slots = BTreeMap::new();
        for (i, name) in names().enumerate() {
            let slot = u8::try_from(i + 1).expect("clock rule column overflow");
            let old = slots.insert(RuleId::from_label(name), slot);
            assert!(old.is_none(), "duplicate clock rule {name}");
        }
        slots
    });
    let mut columns = [0; COLUMNS];
    let mut seen = [false; COLUMNS];
    for (i, id) in rules.ids().iter().enumerate() {
        let &column = registry
            .get(id)
            .unwrap_or_else(|| panic!("unknown clock rule at {i}: {:?}", rules.label_of(i)));
        let slot = usize::from(column) - 1;
        assert!(
            !seen[slot],
            "duplicate clock rule at {i}: {:?}",
            rules.label_of(i)
        );
        seen[slot] = true;
        columns[i] = column;
    }
    let count = seen[..FULL].iter().filter(|&&present| present).count();
    // A historical grammar has no appended laws. A partially installed
    // extension would make an old experiment silently use a different grammar.
    let present = |slots: &[bool]| slots.iter().filter(|&&present| present).count();
    let added = present(&seen[PRODUCT..RUNTIME_EXTRA]);
    // The runtime tier's fusions come whole, and only on top of a runtime
    // grammar that already holds every other appended rule.
    let runtime_added = present(&seen[RUNTIME_EXTRA..]);
    assert!(
        ((matches!(count, RUNTIME | FULL) || count == MACRO && !seen[FULL])
            && seen[..count].iter().all(|&found| found)
            && (added == 0 || added == LAWS.len() + EXTRA_RULES.len())
            && (runtime_added == 0
                || runtime_added == RUNTIME_EXTRA_RULES.len() && added != 0 && count != MACRO))
            // The frame contractions are a declared vocabulary in their own
            // right, with each rule retaining its original column.
            || rules.ids() == crate::math::laws::frame().ids(),
        "unsupported clock vocabulary: {columns:?}"
    );
    columns
}

impl Checked<'_> {
    /// Project the zero-based application count and the balance after this move.
    pub(crate) fn project(&self, step: usize, remaining_after: usize) -> usize {
        self.table.project(step, remaining_after)
    }

    /// A lower unsigned nibble has higher priority. The caller owns ties.
    pub(crate) fn rank(&self, q: usize, g: &EGraph, target: super::RewriteTarget) -> u64 {
        let node = g.as_frozen().node(target.tag);
        let c = self.columns[target.rule_idx.get()];
        assert_ne!(c, 0, "proposal from a foreign rule vocabulary");
        let mut score = self.table.column(q, 0) ^ self.table.column(q, u64::from(c));
        ordered(node, g, |col| score ^= self.table.column(q, col));
        score
    }
}

// This frozen format uses one serialized opcode byte. The pattern indexes
// only the ports and the first representative of each operand, never class IDs.
fn token(node: &ENode) -> u64 {
    match node {
        ENode::Var(v) => 256 + u64::from(*v),
        _ => node.op().map_or(512, |op| {
            let [byte] = op.marshal().to_bytes();
            u64::from(byte)
        }),
    }
}
fn ordered(node: &ENode, g: &EGraph, mut push: impl FnMut(u64)) {
    push(1024 + token(node));
    for (i, &c) in node.children_slice().iter().enumerate() {
        let x = g.nodes(g.find(c)).next().expect("empty operand");
        assert!(i < 32, "clock operand port overflow");
        push(2048 + 1024 * i as u64 + token(x));
        for (j, &d) in x.children_slice().iter().enumerate() {
            assert!(j < 32, "clock grandchild port overflow");
            let y = g.nodes(g.find(d)).next().expect("empty grandchild");
            push(65536 + 1024 * (32 * i + j) as u64 + token(y));
        }
    }
}

#[cfg(test)]
fn reference(plan: Plan, [a, b]: [&[u32]; 2], out: &mut [u32]) {
    let [m, k, n] = plan.product().dimensions();
    assert_eq!([m, k, b.len(), out.len()], [a.len(), 32, n, m * (n / 32)]);
    for (&word, row) in a.iter().zip(out.chunks_exact_mut(n / 32)) {
        for (r, mask) in b.chunks_exact(n / 32).enumerate() {
            if word >> r & 1 != 0 {
                for (dst, src) in row.iter_mut().zip(mask) {
                    *dst ^= src;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn direct(step: usize, left: usize, keys: &[usize]) -> u64 {
        coordinates().fold(0, |sum, [b, r, c]| {
            let active = match r {
                0 => true,
                1..=64 => (step as u64 >> (r - 1)) & 1 != 0,
                _ => (left as u64 >> (r - 65)) & 1 != 0,
            };
            if active {
                keys.iter()
                    .filter(|&&k| k == c)
                    .fold(sum, |x, _| x ^ (1 << b))
            } else {
                sum
            }
        })
    }

    fn packed(i: usize) -> RankTable {
        RankTable::schedule(
            |choices| {
                let [(p, x), (q, y)] = choices;
                assert_eq!(p.dimensions(), [47, 32, 512]);
                assert_eq!(q.dimensions(), [128, 32, 192]);
                // The two (plane 0, bias, key 3074) updates cancel.
                assert_eq!(x, 58. / (47. * 32.));
                assert_eq!(y, 0.5625);
                rows::select(choices[i].0)
            },
            reference,
        )
    }

    #[test]
    fn modes_bind_actual_rule_labels_and_reordering_preserves_their_columns() {
        for rules in [
            RuleSet::production(),
            RuleSet::runtime(),
            RuleSet::products(),
            crate::math::laws::frame().clone(),
        ] {
            let columns = bind(&rules);
            for i in rules.indices() {
                let label = rules.label_of(i.get()).unwrap();
                let c = usize::from(columns[i.get()]);
                if label == "pair-folds" {
                    assert_eq!(c, PRODUCT);
                } else {
                    assert_eq!(names().nth(c - 1), Some(label.as_str()));
                }
            }
        }
        let mut rules = crate::math::all_rules();
        rules.reverse();
        let binding = bind(&RuleSet::new(rules));
        assert_eq!(binding[0] as usize, MACRO);
        assert_eq!(binding[MACRO + LAWS.len() + EXTRA_RULES.len() - 1], 1);
    }

    #[test]
    fn registered_macro_columns_survive_new_laws_without_aliasing() {
        let (base, _) = super::super::super::rule_order::registered(crate::math::all_rules());
        let historical = bind(&RuleSet::new(base));
        assert!(
            historical[..MACRO]
                .iter()
                .copied()
                .map(usize::from)
                .eq(1..=MACRO)
        );
        let table = packed(0);
        for key in PRODUCT..=COLUMNS {
            for q in 0..PATTERNS {
                assert_eq!(table.column(q * table.query_stride, key as u64), 0);
            }
        }
    }

    #[test]
    #[should_panic(expected = "unsupported clock vocabulary")]
    fn missing_only_one_new_law_is_rejected() {
        let mut rules = crate::math::all_rules();
        rules.retain(|r| r.name() != LAWS[0].name);
        bind(&RuleSet::new(rules));
    }

    #[test]
    #[should_panic(expected = "unsupported clock vocabulary")]
    fn partial_grammar_is_rejected_before_ranking() {
        let mut rules = crate::math::all_rules();
        assert!(rules.pop().is_some());
        bind(&RuleSet::new(rules));
    }

    #[test]
    fn live_factor_key_retains_port_order_and_axis_identity() {
        use pixelflow_ir::OpKind;
        let mut g = EGraph::new();
        let x = g.add(ENode::Var(0));
        let y = g.add(ENode::Var(1));
        let xy = g.add(ENode::apply(OpKind::Mul, &[x, y]));
        let z = g.add(ENode::Var(2));
        let xz = g.add(ENode::apply(OpKind::Mul, &[x, z]));
        let a = ENode::apply(OpKind::Add, &[xy, xz]);
        let b = ENode::apply(OpKind::Add, &[xz, xy]);
        let rules = RuleSet::runtime();
        let idx = rules
            .indices()
            .find(|&i| rules.id(i) == RuleId::from_label("factor"))
            .unwrap();
        let table = RankTable::portable();
        let rank = RankTable::checked(&rules, &table);
        let (step, left) = (19, 748);
        let q = rank.project(step, left);
        let ka = [0, 20, 1026, 2052, 65792, 66817, 3076, 98560, 99586];
        let kb = [0, 20, 1026, 2052, 65792, 66818, 3076, 98560, 99585];
        assert_ne!(direct(step, left, &ka), direct(step, left, &kb));
        for (node, keys) in [(a, ka), (b, kb)] {
            let id = g.add(node);
            assert!(rules.rule(idx).apply(&g, id, &node).is_some());
            let mut ports = Vec::new();
            ordered(&node, &g, |key| ports.push(key as usize));
            assert_eq!(ports, keys[2..]);
            assert_eq!(
                rank.rank(
                    q,
                    &g,
                    crate::egraph::RewriteTarget {
                        rule_idx: idx,
                        class_id: id,
                        tag: g.tags(id).next().expect("inserted node")
                    }
                ),
                direct(step, left, &keys)
            );
        }
    }

    #[test]
    fn one_hot_columns_keep_the_same_rank_at_every_step() {
        let columns = [10, 12, 3074, 65540];
        for key in columns {
            let rank = RankTable::test_column(key);
            for step in 0..768 {
                let q = rank.project(step, 767 - step);
                for c in columns {
                    assert_eq!(rank.column(q, c as u64), u64::from(c == key));
                }
            }
        }
    }

    #[test]
    fn both_layouts_match_all_clock_patterns_and_active_keys() {
        let tables = [packed(0), packed(1), RankTable::portable()];
        let columns: BTreeSet<_> = coordinates().map(|[_, _, c]| c).collect();
        let rows: BTreeSet<_> = coordinates()
            .map(|[_, r, _]| r)
            .filter(|&r| r != 0)
            .collect();
        assert_eq!((columns.len(), rows.len()), (47, 7));
        for mask in 0..PATTERNS {
            let (mut step, mut left) = (0, 0);
            for (i, &r) in rows.iter().enumerate() {
                let bit = (mask >> i) & 1;
                if r < 65 {
                    step |= bit << (r - 1);
                } else {
                    left |= bit << (r - 65);
                }
            }
            for &c in columns.iter().chain([2, 999_999].iter()) {
                let expected = direct(step, left, &[c]);
                for table in &tables {
                    let q = table.project(step, left);
                    assert_eq!(table.column(q, c as u64), expected, "query {mask}, key {c}");
                }
            }
        }
    }

    #[test]
    fn packed_matches_sparse_bilinear_form() {
        let tables = [packed(0), packed(1)];
        for t in 0..768 {
            let remaining = 767 - t;
            let keys = [0, t % 69 + 1, 1026, 3074, 3074, 65792, 999_999];
            let expected = direct(t, remaining, &keys);
            for table in &tables {
                let q = table.project(t, remaining);
                let score = keys.iter().fold(0, |x, &c| x ^ table.column(q, c as u64));
                assert_eq!(score, expected, "step {t}");
            }
        }
    }
}
