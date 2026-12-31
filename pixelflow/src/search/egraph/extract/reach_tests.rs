//! Independent set oracle for the selected DAG. No sparse/dense encoding or
//! last-use analysis here. Every row stays available until the root.
use super::*;
use alloc::collections::BTreeSet;

fn append(selection: &mut Selection, children: &[usize]) {
    let i = selection.picks.len();
    assert!(children.iter().all(|&c| c < i));
    selection.operands.extend_from_slice(children);
    selection.root = EClassId(u32::try_from(i).unwrap());
    selection.picks.push(Pick {
        class: selection.root,
        node: ENodeId(i as u64),
        operands_end: selection.operands.len(),
    });
}

fn empty() -> Selection {
    Selection {
        picks: Vec::new(),
        operands: Vec::new(),
        root: EClassId(0),
    }
}

fn reference(
    s: &Selection,
    owns: &[u64],
    scopes: &[Scoped],
    variance: &[Variance],
    prices: &decision::Extraction,
) -> u64 {
    let mut rows: Vec<BTreeSet<usize>> = Vec::new();
    let mut units = Vec::new();
    fn cost(set: &BTreeSet<usize>, units: &[u64]) -> u64 {
        set.iter()
            .fold(0u64, |subtotal, &i| subtotal.saturating_add(units[i]))
    }
    for (i, &scope) in scopes.iter().enumerate() {
        let mut row = BTreeSet::from([i]);
        let deps = s.operands_of(i);
        let extra = match scope {
            Scoped::Plain => {
                for &child in deps {
                    row.extend(&rows[child]);
                }
                0
            }
            Scoped::Fold { index, acc, trips } => {
                let (&init, rest) = deps.split_first().unwrap();
                let (&body, bounds) = rest.split_first().unwrap();
                row.extend(&rows[init]);
                for &bound in bounds {
                    row.extend(&rows[bound]);
                }
                let (inside, outside): (BTreeSet<_>, BTreeSet<_>) = rows[body]
                    .iter()
                    .copied()
                    .partition(|&j| variance[j].depends_on(index) || variance[j].depends_on(acc));
                if trips != 0 {
                    row.extend(outside);
                }
                let n = cost(&inside, &units) as u128 * u128::from(trips);
                n.min(u64::MAX as u128) as u64
            }
            Scoped::If(demand) => {
                let &[mask, yes, no] = deps else {
                    panic!("not an if")
                };
                let (yes, no) = demand.arms(yes, no);
                row.extend(&rows[mask]);
                row.extend(rows[yes].intersection(&rows[no]));
                let left = rows[yes].difference(&row).copied().collect();
                let right = rows[no].difference(&row).copied().collect();
                prices.arms(cost(&left, &units), cost(&right, &units))
            }
        };
        units.push(owns[i].saturating_add(extra));
        rows.push(row);
    }
    cost(rows.last().unwrap(), &units)
}

#[test]
fn final_price_matches_set_union_across_nested_scopes() {
    // Keep one edge to the preceding pick so every pick is live. Other
    // edges may repeat or reach across guards and reductions.
    let mut rng = 9317449u32;
    let mut next = |n: usize| {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        (rng as usize >> 5) % n
    };
    for run in 0..90 {
        let mut s = empty();
        append(&mut s, &[]);
        let mut units = alloc::vec![1u64];
        let mut scopes = alloc::vec![Scoped::Plain];
        for i in 1..(64 + run) {
            let mut children = alloc::vec![i - 1, next(i), next(i)];
            let scope = match next(10) {
                0..=2 => Scoped::If([Demand::Either, Demand::Then, Demand::Else][next(3)]),
                3 | 4 => {
                    children.truncate(2 + next(2));
                    Scoped::Fold {
                        index: 4,
                        acc: 5,
                        trips: if run % 11 == 0 {
                            u64::MAX
                        } else {
                            next(5) as u64
                        },
                    }
                }
                _ => {
                    children.truncate(1 + next(3));
                    Scoped::Plain
                }
            };
            let slot = next(children.len());
            children.swap(0, slot);
            append(&mut s, &children);
            units.push(next(128) as u64);
            scopes.push(scope);
        }
        let mut prices = decision::Extraction::default();
        if run % 2 == 1 {
            prices.guard.extra = 1;
        }
        let variance: Vec<_> = (0..s.len())
            .map(|i| Variance::from_var(4 + (i % 2) as u8))
            .collect();
        let actual = s.dag_price(
            &units,
            super::Scopes {
                shapes: &scopes,
                variance: &variance,
            },
            &prices,
        );
        assert_eq!(
            actual,
            reference(&s, &units, &scopes, &variance, &prices),
            "case {run}"
        );
    }
}

#[test]
fn final_price_of_a_chain_needs_only_two_reach_rows() {
    let mut s = empty();
    let n = 57_726usize;
    append(&mut s, &[]);
    for i in 1..n {
        // Both reads must be counted, even though the price is shared.
        append(&mut s, &[i - 1, i - 1]);
    }
    let budget = 2 * n.div_ceil(REACH_WORD_BITS) * core::mem::size_of::<u64>();
    let total = s.price_selection(
        &alloc::vec![1;n],
        super::Scopes {
            shapes: &alloc::vec![Scoped::Plain;n],
            variance: &alloc::vec![Variance::CONST;n],
        },
        &decision::Extraction::default(),
        ReachSets::new(n, budget),
    );
    assert_eq!(total, n as u64);
}
