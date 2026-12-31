//! Sorted finite multisets. Keys are e-classes or residual domain digits.
//! A match preserves every occurrence in the common part or its residual.
type Bag<T> = Vec<(T, u64)>;
pub(super) fn split<T: Copy + Ord>(left: &[(T, u64)], right: &[(T, u64)]) -> [Bag<T>; 3] {
    let mut common = Vec::new();
    let mut l = Vec::new();
    let mut r = Vec::new();
    let mut a = left.iter().copied().peekable();
    let mut b = right.iter().copied().peekable();
    while let (Some(&(x, m)), Some(&(y, n))) = (a.peek(), b.peek()) {
        match x.cmp(&y) {
            std::cmp::Ordering::Less => l.push(a.next().expect("left key")),
            std::cmp::Ordering::Greater => r.push(b.next().expect("right key")),
            std::cmp::Ordering::Equal => {
                a.next();
                b.next();
                common.push((x, m.min(n)));
                if m > n {
                    l.push((x, m - n));
                }
                if n > m {
                    r.push((x, n - m));
                }
            }
        }
    }
    l.extend(a);
    r.extend(b);
    [common, l, r]
}

use std::collections::BTreeMap;
/// Meet all equations bearing the same variable, then subtract exactly once.
pub(super) fn match_groups<T: Copy + Ord, V: Copy + Ord>(
    groups: Vec<(Option<V>, Bag<T>)>,
) -> (BTreeMap<V, Bag<T>>, Vec<Bag<T>>) {
    let mut shared = BTreeMap::<V, Bag<T>>::new();
    for (key, bag) in &groups {
        if let Some(k) = key {
            shared
                .entry(*k)
                .and_modify(|xs| {
                    let [common, _, _] = split(xs, bag);
                    *xs = common
                })
                .or_insert_with(|| bag.clone());
        }
    }
    let rests = groups
        .into_iter()
        .map(|(k, xs)| match k {
            None => xs,
            Some(v) => {
                let [_, rest, missing] = split(&xs, &shared[&v]);
                assert!(missing.is_empty());
                rest
            }
        })
        .collect();
    (shared, rests)
}
