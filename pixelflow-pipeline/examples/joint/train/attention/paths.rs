//! Learned ordering within a frontier of legal bound transformations.
use pixelflow_search::egraph::native::BoundEdit;
use serde::{Deserialize, Serialize};
use std::path::Path;

type Atom = (Vec<u16>, u64);

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Key {
    pub(crate) remaining: u64,
    pub(crate) support: Vec<Atom>,
}
impl Key {
    pub(crate) fn observe(edit: &BoundEdit<'_>) -> Self {
        Self::from_support(edit.remaining, edit.transformation_key())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub(crate) enum Mode {
    Current,
    Future,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Clocks {
    pub(crate) same_image: bool,
    /// [independent timing window][action in this pair]
    pub(crate) windows: [[u64; 2]; 2],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Pair {
    pub(crate) context: String,
    pub(crate) keys: [Key; 2],
    pub(crate) clocks: Clocks,
}

use super::preunion::joint_sweep::direct::rows::learn::objective::{
    LOG_BOUND, Objective as Corpus,
};
use super::{Factor, Masks, Objective, Parity, Prices, Pullback, Supports, apply_direction};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, OpenOptions};
use std::io::Write;

const FORMAT: &str = "bound-edit-gf2/v1";
const RULE: &[u16] = &[2, 0];

impl Mode {
    fn sees(self, (path, _): &Atom) -> bool {
        match path.first().expect("empty transformation port address") {
            2 => true,
            3 => self == Self::Future,
            prefix => panic!("unknown transformation support prefix {prefix}"),
        }
    }
}

impl Key {
    pub(crate) fn from_support(remaining: u64, support: Vec<Atom>) -> Self {
        let key = Self { remaining, support };
        key.check();
        key
    }
    fn check(&self) {
        assert!(self.remaining > 0, "exhausted path has no legal decision");
        assert!(
            self.support.windows(2).all(|p| p[0].0 < p[1].0),
            "unordered or duplicate legal edit port"
        );
        assert!(
            self.support.iter().all(|a| Mode::Future.sees(a)),
            "unknown edit support"
        );
        assert!(
            self.support.iter().any(|(p, _)| p == RULE),
            "missing transformation rule"
        );
    }
}

/// Q16 log gain sums use the existing word-kernel corpus objective.
/// Positive values favor the second terminal program. Equal images cancel
/// symbolically. A missing measurement for a different program is an error.
impl Clocks {
    fn times(self, window: usize) -> [i128; 2] {
        assert!(
            self.windows.iter().flatten().all(|&x| x > 0)
                || (self.same_image && self.windows == [[0; 2]; 2]),
            "missing matched path clock"
        );
        if self.same_image {
            [1, 1]
        } else {
            self.windows[window].map(i128::from)
        }
    }
}

pub(crate) fn confirm(corpus: &[Clocks]) -> bool {
    let all = Masks::new(1, corpus.len(), |_, _| true);
    let mut objective = Corpus::new(&all);
    let mut accept = true;
    for w in 0..2 {
        let times = corpus.iter().map(|c| c.times(w)).collect::<Vec<_>>();
        let (gain, bound) = objective.score(&times);
        eprintln!("PATH_CORPUS {w} gain_q16={gain} bound={bound}");
        accept &= gain > bound;
    }
    accept
}

/// Project a query (1, remaining[0], ..., remaining[63]) onto one
/// transformation atom. A row stores the trained coefficients directly.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Weight {
    atom: Option<Atom>,
    bias: bool,
    budget: u64,
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Evidence {
    pub(crate) identical: usize,
    pub(crate) tied: usize,
    pub(crate) inconclusive: usize,
    pub(crate) measured: usize,
    pub(crate) updates: usize,
    pub(crate) initial_loss: i64,
    pub(crate) final_loss: i64,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Head {
    format: String,
    pub(crate) mode: Mode,
    weights: Vec<Weight>,
    pub(crate) evidence: Evidence,
}

impl Head {
    /// A lower priority wins. The runner owns eligibility and stable ties.
    pub(crate) fn priority(&self, key: &Key) -> u8 {
        let mut positive = false;
        for w in &self.weights {
            let on = w.bias ^ ((key.remaining & w.budget).count_ones() & 1 != 0);
            positive ^= on
                && w.atom
                    .as_ref()
                    .is_none_or(|a| key.support.binary_search(a).is_ok());
        }
        u8::from(!positive)
    }
    fn check(&self) {
        assert_eq!(self.format, FORMAT, "unknown path attention encoding");
        assert!(
            self.weights.windows(2).all(|w| w[0].atom < w[1].atom),
            "unordered or duplicate path weights"
        );
        for w in &self.weights {
            assert!(w.bias || w.budget != 0, "empty path coefficient");
            assert!(
                w.atom.as_ref().is_none_or(|a| self.mode.sees(a)),
                "illegal path weight for mode"
            );
        }
    }
    pub(crate) fn save(&self, path: &Path) {
        self.check();
        let bytes = serde_json::to_vec_pretty(self).expect("encode path attention");
        let mut out = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(path)
            .expect("create fresh path checkpoint");
        out.write_all(&bytes).expect("write path checkpoint");
        out.sync_all().expect("sync path checkpoint");
    }
    pub(crate) fn load(path: &Path) -> Self {
        let h = Self::read(path);
        assert!(
            !h.has_ordered(),
            "ordered prefix model requires the ordered DAG reader"
        );
        h
    }
    pub(crate) fn load_ordered(path: &Path) -> Self {
        let h = Self::read(path);
        assert!(
            h.has_ordered() && h.mode == Mode::Current,
            "expected an ordered prefix model"
        );
        h
    }
    fn has_ordered(&self) -> bool {
        self.weights
            .iter()
            .any(|w| w.atom.as_ref().is_some_and(|a| a.0.starts_with(&[2, 8])))
    }
    fn read(path: &Path) -> Self {
        let file = File::open(path).expect("open path checkpoint");
        let head: Self = serde_json::from_reader(file).expect("decode path checkpoint");
        head.check();
        assert!(
            !head.weights.iter().any(|w| w
                .atom
                .as_ref()
                .is_some_and(|a| a.0.starts_with(&[3, u16::MAX]))),
            "offline continuation probes cannot be served by a normal matcher"
        );
        head
    }
}

struct Case<'a> {
    keys: &'a [Key; 2],
    factor: Factor,
}

fn labels<'a>(pairs: &'a [Pair], evidence: &mut Evidence) -> Vec<Case<'a>> {
    let mut contexts = BTreeSet::new();
    for p in pairs {
        assert!(
            !p.context.trim().is_empty() && contexts.insert(&p.context),
            "empty or duplicate matched fork {}",
            p.context
        );
        p.keys.iter().for_each(Key::check);
        assert_eq!(
            p.keys[0].remaining, p.keys[1].remaining,
            "unmatched path budgets"
        );
    }
    let all = Masks::new(1, pairs.len(), |_, _| true);
    let objective = Corpus::new(&all);
    let [a, b] = [0, 1].map(|w| {
        let times = pairs.iter().map(|p| p.clocks.times(w)).collect::<Vec<_>>();
        objective.differences(&times)
    });
    let mut cases = vec![];
    for (p, (x, y)) in pairs.iter().zip(a.into_iter().zip(b)) {
        if p.clocks.same_image {
            evidence.identical += 1;
        } else if p.clocks.windows.iter().all(|[u, v]| u == v) {
            evidence.tied += 1;
        } else if x.signum() != y.signum() || x.abs().min(y.abs()) <= LOG_BOUND {
            evidence.inconclusive += 1;
        } else {
            // Both windows must support the preference. A strict win has
            // exactly one set output bit. The two ties both count as errors.
            let factor = Factor {
                case: cases.len(),
                x: 0,
                y: Some(1),
                bad: if x > 0 { 0b1011 } else { 0b1101 },
                weight: x.abs().min(y.abs()),
            };
            cases.push(Case {
                keys: &p.keys,
                factor,
            });
        }
    }
    evidence.measured = cases.len();
    cases
}

/// The shared coefficient at q×k may affect either score or both. These
/// directions occupy disjoint columns of the packed training matrix.
const RESPONSES: [[bool; 2]; 3] = [[true, false], [false, true], [true, true]];

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct Edit<'a> {
    query: u64,
    atom: Option<&'a Atom>,
    // A second-order update to the atom and its intercept. This also lets
    // an absent atom win from a tied start where flipping either alone fails.
    complement: bool,
}

fn dictionary<'a>(cases: &[Case<'a>], mode: Mode) -> (Vec<Edit<'a>>, Masks) {
    let n = cases.len();
    let mut atoms = BTreeMap::new();
    for (i, c) in cases.iter().enumerate() {
        for (j, k) in c.keys.iter().enumerate() {
            for a in k.support.iter().filter(|a| mode.sees(a)) {
                atoms.entry(a).or_insert_with(|| vec![0u8; n])[i] |= 1 << j;
            }
        }
    }
    // A raw bit of the available budget or its constant. Equal responses
    // for this corpus are contracted once, with a stable representative.
    let mut query = BTreeMap::new();
    for mask in std::iter::once(0).chain((0..u64::BITS).map(|b| 1u64 << b)) {
        let on = cases
            .iter()
            .map(|c| mask == 0 || c.keys[0].remaining & mask != 0)
            .collect::<Vec<_>>();
        if on.contains(&true) {
            query.entry(on).or_insert(mask);
        }
    }
    let mut columns = BTreeMap::new();
    let bias = vec![3; n];
    for (active, q) in query {
        for (a, present) in
            std::iter::once((None, &bias)).chain(atoms.iter().map(|(&a, p)| (Some(a), p)))
        {
            for &complement in if a.is_some() {
                &[false, true][..]
            } else {
                &[false][..]
            } {
                let row = present
                    .iter()
                    .zip(&active)
                    .map(|(&v, &on)| {
                        if !on {
                            0
                        } else if complement {
                            v ^ 3
                        } else {
                            v
                        }
                    })
                    .collect::<Vec<_>>();
                if row.iter().all(|&v| v == 0) {
                    continue;
                }
                let edit = Edit {
                    query: q,
                    atom: a,
                    complement,
                };
                let previous = columns.entry(row).or_insert(edit);
                *previous = edit.min(*previous);
            }
        }
    }
    // Use a canonical tie order independent of scene and branch order.
    let ordered: BTreeMap<_, _> = columns.into_iter().map(|(k, v)| (v, k)).collect();
    let (edits, incidence): (Vec<_>, Vec<_>) = ordered.into_iter().unzip();
    let width = RESPONSES.len().checked_mul(n).expect("path response size");
    let basis = Masks::new(edits.len(), width, |r, i| {
        usize::from(incidence[r][i / 3]) == 1 + i % 3
    });
    (edits, basis)
}

/// Decode the two predictions from the three disjoint direction lanes.
fn state(predictions: &Masks, case: usize) -> usize {
    let start = 3 * case;
    let both = predictions.at(0, start + 2);
    usize::from(predictions.at(0, start) ^ both)
        + 2 * usize::from(predictions.at(0, start + 1) ^ both)
}

fn credit(cases: &[Case<'_>], p: &Masks, back: &mut Pullback<'_>) -> i64 {
    let mut loss = 0_i64;
    back.live[0] = false;
    for case in cases {
        let f = case.factor;
        let at = state(p, f.case);
        if f.at(at) {
            loss = loss.checked_add(f.weight).expect("path error overflow");
        }
        for (j, edit) in RESPONSES.into_iter().enumerate() {
            let response = f.gain(at, edit);
            back.credit[3 * f.case + j] = response;
            back.live[0] |= response != 0;
        }
    }
    loss
}

fn weights(selected: BTreeSet<Edit<'_>>) -> Vec<Weight> {
    let mut rows = BTreeMap::new();
    for edit in selected {
        let mut flip = |atom: Option<&Atom>| {
            let w = rows.entry(atom.cloned()).or_insert_with(|| Weight {
                atom: atom.cloned(),
                bias: false,
                budget: 0,
            });
            if edit.query == 0 {
                w.bias ^= true;
            } else {
                w.budget ^= edit.query;
            }
        };
        flip(edit.atom);
        if edit.complement {
            flip(None);
        }
    }
    rows.into_values()
        .filter(|w| w.bias || w.budget != 0)
        .collect()
}

/// Train only on legal, matched terminal comparisons. No identity, timing
/// or terminal information enters the query or the inference dictionary.
pub(crate) fn fit(pairs: &[Pair], mode: Mode) -> Head {
    let mut head = Head {
        format: FORMAT.into(),
        mode,
        weights: vec![],
        evidence: Evidence::default(),
    };
    let cases = labels(pairs, &mut head.evidence);
    if cases.is_empty() {
        eprintln!(
            "PATH_FIT neutral, no confirmed preferences: {:?}",
            head.evidence
        );
        return head;
    }
    let (edits, basis) = dictionary(&cases, mode);
    let bias = edits
        .iter()
        .position(|e| e.atom.is_none() && e.query == 0)
        .expect("missing path intercept");
    let supports = Supports::with_intercept(&basis, Objective::Pullback, bias);
    let mut forward = Parity::zero(1, &basis, Prices::default());
    let mut backward = Pullback::new(&supports, 1, &[], Prices::default());
    let mut selected = BTreeSet::new();
    let mut loss = credit(&cases, forward.result(), &mut backward);
    head.evidence.initial_loss = loss;
    while let Some((direction, bit, gain)) = backward.best_direction() {
        assert_eq!(direction, (0, None));
        let next = edits[bit];
        if !selected.remove(&next) {
            assert!(selected.insert(next));
        }
        apply_direction(&mut forward, direction, bit);
        let after = credit(&cases, forward.result(), &mut backward);
        assert_eq!(
            loss.checked_sub(after),
            Some(gain),
            "incorrect joint path response"
        );
        loss = after;
        head.evidence.updates += 1;
    }
    head.weights = weights(selected);
    head.evidence.final_loss = loss;
    head.check();
    for case in cases {
        let [a, b] = case.keys.each_ref().map(|k| head.priority(k));
        let deployed = usize::from(a == 0) + 2 * usize::from(b == 0);
        assert_eq!(
            deployed,
            state(forward.result(), case.factor.case),
            "path deployment drift"
        );
    }
    eprintln!("PATH_FIT {:?} {:?}", mode, head.evidence);
    head
}

pub(crate) mod packed;

// Diagnostic inverse problem: which measured two-step paths can the current
// linear head realize at both budget queries? Prefix members must rank
// behind the chosen move, later members are unconstrained (stable ties).
// Contradictions are reported, never replaced with unobserved clocks.
pub(crate) fn interpolate(rows: &[(Key, bool)], mode: Mode) -> Result<Head, usize> {
    type Column = (u64, Option<Atom>);
    let mut basis: BTreeMap<Column, (BTreeSet<Column>, bool)> = BTreeMap::new();
    for (i, (key, target)) in rows.iter().enumerate() {
        assert!(
            matches!(key.remaining, 1 | 2),
            "teaching experiment needs two queries"
        );
        let mut active = key
            .support
            .iter()
            .filter(|a| mode.sees(a))
            .map(|a| (key.remaining, Some(a.clone())))
            .collect::<BTreeSet<_>>();
        active.insert((key.remaining, None));
        let mut rhs = *target;
        loop {
            let Some(first) = active.first().cloned() else {
                if rhs {
                    return Err(i);
                }
                break;
            };
            if let Some((row, out)) = basis.get(&first) {
                active = active.symmetric_difference(row).cloned().collect();
                rhs ^= out;
            } else {
                basis.insert(first, (active, rhs));
                break;
            }
        }
    }
    let mut chosen = BTreeSet::new();
    for (id, (row, out)) in basis.iter().rev() {
        if row.intersection(&chosen).fold(*out, |r, _| !r) {
            chosen.insert(id.clone());
        }
    }
    let mut projected = BTreeMap::new();
    for (query, atom) in chosen {
        *projected.entry(atom).or_insert(0u64) |= query;
    }
    let model = Head {
        format: FORMAT.into(),
        mode,
        weights: projected
            .into_iter()
            .map(|(atom, budget)| Weight {
                atom,
                budget,
                bias: false,
            })
            .collect(),
        evidence: Evidence::default(),
    };
    model.check();
    for (k, y) in rows {
        assert_eq!(
            model.priority(k) == 0,
            *y,
            "failed to reconstruct an admitted preference"
        );
    }
    Ok(model)
}

#[cfg(test)]
mod tests;
