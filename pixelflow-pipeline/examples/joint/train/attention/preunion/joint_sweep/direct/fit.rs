//! One price gate P chooses which of two extracted terms reaches emission.
//! A single sweep gate has two possible responses R and C, one per term.
//! Conditional loss is a sum of factors on (P,R) and (P,C). Both mixed
//! derivatives matter even when a term is currently unreachable.
use super::*;
use pixelflow_codegen::packed::projection::{Masks, Parity, Signed};
use pixelflow_search::contraction::rows::updates::Prices;
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

type Gates = [Gate; 2];

struct Basis {
    keys: Vec<Option<Key>>,
    masks: Masks,
}

impl Basis {
    fn new(data: &[&Sample]) -> Self {
        assert!(!data.is_empty(), "empty conditional fit");
        // One exact key can occur at several sites on the same input.
        // Intern equal incidence columns before packing the products.
        // Work per key scales with its occurrences, not the corpus size.
        let mut postings = BTreeMap::<&Key, Vec<usize>>::new();
        for (i, s) in data.iter().enumerate() {
            for (j, input) in s.keys.iter().enumerate() {
                for k in input {
                    let positions = postings.entry(k).or_default();
                    let slot = 3 * i + j;
                    if positions.last() != Some(&slot) {
                        positions.push(slot);
                    }
                }
            }
        }
        let mut seen = BTreeMap::<Vec<usize>, Option<&Key>>::new();
        seen.insert((0..3 * data.len()).collect(), None);
        for (k, slots) in postings {
            // BTreeMap visits keys in lexical order. Among equivalent
            // supports prefer bias, then shortest path, then lexical order.
            let best = seen.entry(slots).or_insert(Some(k));
            if best.is_some_and(|old| k.path.len() < old.path.len()) {
                *best = Some(k);
            }
        }
        let mut keys = Vec::with_capacity(seen.len());
        let mut inputs = Vec::with_capacity(seen.len());
        for (slots, key) in seen {
            let mut present = vec![[false; 3]; data.len()];
            for pos in slots {
                present[pos / 3][pos % 3] = true;
            }
            keys.push(key.cloned());
            inputs.push(present);
        }
        // Each coordinate contributes P, R, C, P AND R and P AND C.
        // The two sweep terms never interact with one another.
        let masks = Masks::new(5 * keys.len(), data.len(), |row, i| {
            let [p, r, c] = inputs[row / 5][i];
            [p, r, c, p & r, p & c][row % 5]
        });
        Self { keys, masks }
    }
    fn counts(&self, j: usize) -> [u32; 5] {
        std::array::from_fn(|a| {
            self.masks
                .row(5 * j + a)
                .iter()
                .map(|x| x.count_ones())
                .sum()
        })
    }
}

fn factors(data: &[&Sample]) -> Vec<Factor> {
    let mut result = Vec::new();
    for (case, s) in data.iter().enumerate() {
        let offset = if s.prior { 3 } else { 0 };
        for (k, &weight) in s.cost.iter().enumerate() {
            assert!(weight >= 0, "negative regret");
            result.push(Factor {
                case,
                x: 0,
                y: Some(1 + (k & 1)),
                bad: 1 << (k ^ offset),
                weight,
            });
        }
    }
    result
}

fn credits(f: &[Factor], pred: &Masks) -> Vec<i64> {
    let n = pred.cols();
    let mut credit = vec![0i64; 5 * n];
    for &a in f {
        let j = a.y.expect("missing conditional sweep");
        let at = a.index(pred);
        let gp = a.gain(at, [true, false]);
        let gs = a.gain(at, [false, true]);
        let mixed = a
            .gain(at, [true, true])
            .checked_sub(gp)
            .and_then(|x| x.checked_sub(gs))
            .expect("mixed gain overflow");
        for (row, value) in [(0, gp), (j, gs), (j + 2, mixed)] {
            let v = &mut credit[row * n + a.case];
            *v = v.checked_add(value).expect("credit overflow");
        }
    }
    credit
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, serde::Serialize)]
enum Edit {
    Price,
    Sweep,
    Both,
}
impl Edit {
    fn changes(self) -> &'static [usize] {
        match self {
            Self::Price => &[0],
            Self::Sweep => &[1, 2],
            Self::Both => &[0, 1, 2],
        }
    }
}

fn best(basis: &Basis, projection: &Signed<'_>) -> Option<(i64, usize, Edit)> {
    let mut next = None;
    for (j, k) in basis.keys.iter().enumerate() {
        let [p, r, c, pr, pc]: [i64; 5] = std::array::from_fn(|a| projection.row(a)[j * 5 + a]);
        let s = r.checked_add(c).expect("sweep gain overflow");
        let both = [p, s, pr, pc]
            .into_iter()
            .try_fold(0i64, i64::checked_add)
            .expect("joint gain overflow");
        let [np, nr, nc, _, _] = basis.counts(j);
        // On equal gain favor broader support among the edited inputs,
        // then a shorter probe and a single gate. Remaining ties are stable.
        for (edit, gain, width) in [
            (Edit::Price, p, np),
            (Edit::Sweep, s, nr + nc),
            (Edit::Both, both, np + nr + nc),
        ] {
            let value = (
                gain,
                width,
                Reverse((k.as_ref().map_or(0, |v| v.path.len()), edit, j)),
            );
            if gain > 0 && next.is_none_or(|before| before < value) {
                next = Some(value);
            }
        }
    }
    next.map(|(gain, _, Reverse((_, edit, j)))| (gain, j, edit))
}

fn toggle(g: &mut Gate, key: &Option<Key>) {
    let Some(k) = key else {
        g.bias ^= true;
        return;
    };
    match g.keys.binary_search(k) {
        Ok(i) => {
            g.keys.remove(i);
        }
        Err(i) => g.keys.insert(i, k.clone()),
    }
}

fn objective(model: &Gates, data: &[&Sample]) -> i64 {
    data.iter()
        .map(|s| {
            let bit = |g: &Gate, j: usize| {
                g.keys
                    .iter()
                    .fold(s.prior ^ g.bias, |a, k| a ^ s.keys[j].contains(k))
            };
            let price = usize::from(bit(&model[0], 0));
            let sweep = usize::from(bit(&model[1], price + 1));
            s.cost[price + 2 * sweep]
        })
        .try_fold(0i64, i64::checked_add)
        .expect("conditional loss overflow")
}

#[derive(serde::Serialize)]
struct Step {
    gates: Gates,
    loss: i64,
    gain: i64,
    edit: Option<Edit>,
    key: Option<Key>,
    support: [u32; 5],
}

fn solve(data: &[&Sample]) -> Vec<Step> {
    let basis = Basis::new(data);
    let f = factors(data);
    let mut forward = Parity::zero(3, &basis.masks, Prices::default());
    let mut backward = Signed::new(5, &basis.masks, Prices::default());
    let mut gates = ["price", "sweep"].map(|scope| Gate {
        scope: scope.into(),
        row: "columns".into(),
        bias: false,
        keys: vec![],
    });
    let mut before = loss(&f, forward.result());
    assert_eq!(before, objective(&gates, data));
    let mut steps = vec![Step {
        gates: gates.clone(),
        loss: before,
        gain: 0,
        edit: None,
        key: None,
        support: [0; 5],
    }];
    loop {
        let _schedule = backward.replace(&credits(&f, forward.result()));
        let Some((gain, j, edit)) = best(&basis, &backward) else {
            break;
        };
        let key = &basis.keys[j];
        if edit != Edit::Sweep {
            toggle(&mut gates[0], key);
        }
        if edit != Edit::Price {
            toggle(&mut gates[1], key);
        }
        let changes = edit
            .changes()
            .iter()
            .map(|&i| (i, 5 * j + i))
            .collect::<Vec<_>>();
        let _schedule = forward.toggle(&changes);
        let after = loss(&f, forward.result());
        assert_eq!(before - after, gain, "predicted conditional gain");
        assert_eq!(after, objective(&gates, data), "direct policy diverged");
        steps.push(Step {
            gates: gates.clone(),
            loss: after,
            gain,
            edit: Some(edit),
            key: key.clone(),
            support: basis.counts(j),
        });
        before = after;
    }
    steps
}

/// Select a positive update count by training-family cross-validation.
/// Record the untrained and fully converged references separately.
pub(super) fn train(samples: &[Sample], dir: &Path) -> Gates {
    let all = samples.iter().collect::<Vec<_>>();
    let steps = solve(&all);
    assert!(
        steps.len() > 1,
        "conditional head failed to improve on its prior"
    );
    let families = samples
        .iter()
        .map(|s| s.name.split('/').next().unwrap())
        .collect::<BTreeSet<_>>();
    let mut cv = vec![0i64; steps.len()];
    let mut folds = BTreeMap::new();
    for name in families {
        let prefix = format!("{name}/single/");
        let train = samples
            .iter()
            .filter(|s| !s.name.split('/').take(2).any(|x| x == name))
            .collect::<Vec<_>>();
        let test = samples
            .iter()
            .filter(|s| s.name.starts_with(&prefix))
            .collect::<Vec<_>>();
        assert!(!test.is_empty(), "missing base {name}");
        let path = solve(&train);
        let mut scores = vec![];
        for (i, total) in cv.iter_mut().enumerate() {
            let v = objective(&path[i.min(path.len() - 1)].gates, &test);
            *total = total.checked_add(v).expect("validation overflow");
            scores.push(v);
        }
        folds.insert(name, scores);
    }
    let selected = (1..cv.len())
        .min_by_key(|&i| (cv[i], i))
        .expect("positive update");
    let report = serde_json::json!({"steps":steps,"selected":selected,"cv":cv,"folds":folds,
        "prior":steps[0].loss,"full":steps.last().unwrap().loss,
        "support_order":["price","sweep_r","sweep_c","price_r","price_c"]});
    save(dir, "direct-fit.json", &report);
    steps[selected].gates.clone()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn key() -> Key {
        Key {
            path: vec![1, 0],
            token: 29,
        }
    }
    #[test]
    fn joint_flip_switches_the_observed_term() {
        // Bias cannot improve this pair. The individual flips lose or
        // break even. Switching term makes the sweep key become active.
        let a = Sample {
            name: "a".into(),
            keys: [vec![key()], vec![], vec![key()]],
            prior: false,
            cost: [50, 70, 80, 0],
        };
        let b = Sample {
            name: "b".into(),
            keys: [vec![], vec![], vec![]],
            prior: false,
            cost: [0, 100, 100, 100],
        };
        let steps = solve(&[&a, &b]);
        assert_eq!(steps.len(), 2);
        assert_eq!(steps[1].edit, Some(Edit::Both));
        assert_eq!(steps[1].key, Some(key()));
        assert_eq!(steps[1].gain, 50);
    }
    #[test]
    fn joint_flip_cannot_use_a_disappearing_sweep_key() {
        let a = Sample {
            name: "a".into(),
            keys: [vec![key()], vec![key()], vec![]],
            prior: true,
            cost: [0, 80, 70, 50],
        };
        let b = Sample {
            name: "b".into(),
            keys: [vec![], vec![], vec![]],
            prior: false,
            cost: [0, 100, 100, 100],
        };
        let steps = solve(&[&a, &b]);
        assert_eq!(steps[1].gain, 50);
        assert_eq!(steps[1].edit, Some(Edit::Both));
    }
}
