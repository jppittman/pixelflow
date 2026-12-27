//! Sparse finite differences of the compiler's decision trace. Only measured
//! endpoints in the same continuation can create an edge.
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(super) enum Signal {
    Shared,
    Count,
    Reach,
    Hidden,
    Configured,
}

/// Intervention identity (row or platform column, scope). Visits name the
/// downstream row. Never infer that every scope of the source caused it.
pub(super) type Control<'a> = (&'a str, &'a str);
type Effects = BTreeMap<String, Signal>;

type ByScope = BTreeMap<String, BTreeMap<usize, Effects>>;

pub(super) struct Contrast<'a, K> {
    pub source: Control<'a>,
    pub case: usize,
    pub identical: bool,
    pub counts: [&'a BTreeMap<K, usize>; 2],
}

#[derive(Default)]
pub(super) struct Dependencies(BTreeMap<String, ByScope>);

impl Dependencies {
    pub(super) fn record<K: Ord + AsRef<str>>(
        &mut self,
        contrast: Contrast<'_, K>,
        configured: impl Fn(&K) -> bool,
    ) {
        let Contrast {
            source: (source, scope),
            case,
            identical,
            counts: [a, b],
        } = contrast;
        for key in a.keys().chain(b.keys().filter(|k| !a.contains_key(k))) {
            let row = key.as_ref();
            let (left, right) = (a.get(key), b.get(key));
            if source == row || left == right {
                continue;
            }
            let kind = if left.is_some() == right.is_some() {
                Signal::Count
            } else if !identical {
                Signal::Reach
            } else if configured(key) {
                Signal::Configured
            } else {
                Signal::Hidden
            };
            let edge = self
                .0
                .entry(source.into())
                .or_default()
                .entry(scope.into())
                .or_default()
                .entry(case)
                .or_default()
                .entry(row.into())
                .or_insert(kind);
            *edge = (*edge).max(kind);
        }
    }

    pub(super) fn signal(&self, x: Control, y: Control, case: usize) -> Option<Signal> {
        if x.0 == y.0 {
            return None;
        }
        let effects = |(r, s): Control| self.0.get(r)?.get(s)?.get(&case);
        let (a, b) = (effects(x), effects(y));
        let direct = a.and_then(|v| v.get(y.0)).max(b.and_then(|v| v.get(x.0)));
        direct.copied().or_else(|| {
            let b = b?;
            a?.keys()
                .any(|r| b.contains_key(r))
                .then_some(Signal::Shared)
        })
    }

    pub(super) fn rank(
        &self,
        x: Control,
        y: Control,
        cases: impl Iterator<Item = usize>,
    ) -> [usize; 5] {
        let mut score = [0; 5];
        for s in cases.filter_map(|i| self.signal(x, y, i)) {
            score[Signal::Configured as usize - s as usize] += 1;
        }
        score
    }

    // Rank before matching. Spend one slot per row pair, using its
    // strongest observed source scope. Input order breaks ties.
    pub(super) fn ranked(
        &self,
        names: &[Control],
        cases: usize,
    ) -> Vec<(usize, usize, [usize; 5])> {
        let mut pairs = Vec::new();
        if self.0.is_empty() {
            return pairs;
        }
        for (i, x) in names.iter().enumerate() {
            for (j, y) in names.iter().enumerate().skip(i + 1) {
                let score = self.rank(*x, *y, 0..cases);
                if score != [0; 5] {
                    pairs.push((i, j, score));
                }
            }
        }
        pairs.sort_by_key(|p| std::cmp::Reverse(p.2));
        let mut used = BTreeSet::new();
        pairs.retain(|&(i, j, _)| {
            let mut rows = [names[i].0, names[j].0];
            rows.sort();
            used.insert(rows)
        });
        pairs
    }
}

#[cfg(test)]
mod tests {
    use super::{Contrast, Dependencies, Signal::*};
    #[test]
    fn identical_code_still_exposes_a_configured_decision() {
        let mut d = Dependencies::default();
        let a = [("producer", 1)].into();
        let b = [("producer", 2), ("consumer", 1)].into();
        for _ in 0..3 {
            d.record(
                Contrast {
                    source: ("producer", ""),
                    case: 0,
                    identical: true,
                    counts: [&a, &b],
                },
                |_| true,
            );
        }
        d.record(
            Contrast {
                source: ("producer", ""),
                case: 1,
                identical: false,
                counts: [&b, &a],
            },
            |_| true,
        );
        assert_eq!(
            d.signal(("consumer", ""), ("producer", ""), 0),
            Some(Configured)
        );
        assert_eq!(
            d.rank(("producer", ""), ("consumer", ""), 0..3),
            [1, 0, 1, 0, 0]
        );
        assert_eq!(d.signal(("producer", ""), ("producer", ""), 1), None);
    }

    #[test]
    fn price_and_scoped_interventions_compete_without_duplicating_rows() {
        let mut d = Dependencies::default();
        let a = [("other", 1)].into();
        let b = [("other", 1), ("next", 1)].into();
        let names = [("cost", "a"), ("cost", "b"), ("next", "c"), ("price", "")];
        d.record(
            Contrast {
                source: names[1],
                case: 0,
                identical: true,
                counts: [&a, &b],
            },
            |_| true,
        );
        d.record(
            Contrast {
                source: names[3],
                case: 0,
                identical: false,
                counts: [&a, &b],
            },
            |_| false,
        );
        assert_eq!(d.signal(names[0], names[2], 0), None);
        assert_eq!(
            d.ranked(&names, 1)
                .iter()
                .map(|&(x, y, _)| (x, y))
                .collect::<Vec<_>>(),
            [(1, 2), (2, 3), (1, 3)]
        );
    }

    #[test]
    fn shared_observations_require_a_common_case() {
        let mut d = Dependencies::default();
        let a = [("downstream", 2)].into();
        let b = [("downstream", 1)].into();
        d.record(
            Contrast {
                source: ("first", ""),
                case: 0,
                identical: false,
                counts: [&a, &b],
            },
            |_| false,
        );
        d.record(
            Contrast {
                source: ("second", ""),
                case: 1,
                identical: false,
                counts: [&a, &b],
            },
            |_| false,
        );
        assert_eq!(d.signal(("first", ""), ("second", ""), 0), None);
        d.record(
            Contrast {
                source: ("second", ""),
                case: 0,
                identical: false,
                counts: [&b, &a],
            },
            |_| false,
        );
        assert_eq!(d.signal(("first", ""), ("second", ""), 0), Some(Shared));
        assert_eq!(d.signal(("first", ""), ("downstream", ""), 0), Some(Count));
    }
}
