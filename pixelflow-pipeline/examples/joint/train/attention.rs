//! Fit the binary attention map from matched terminal measurements. Each
//! sample stays attached to its own source query through the backward pass.
use super::*;
mod matched;
pub(crate) mod paths;
mod preunion;
use pixelflow_pipeline::dag_attention::{Column, Policy, Query, support};
pub use preunion::run as preunion;
use serde_json::Value;
use std::cmp::Reverse;
use std::fs::read_to_string;

#[derive(Debug, Clone, Copy)]
struct Factor {
    case: usize,
    x: usize,
    y: Option<usize>,
    // Boolean error in the four intervention corners, little-endian.
    bad: u8,
    weight: i64,
}
impl Factor {
    fn at(self, i: usize) -> bool {
        self.bad & (1 << i) != 0
    }
    fn index(self, prediction: &Masks) -> usize {
        usize::from(prediction.at(self.x, self.case))
            + 2 * usize::from(self.y.is_some_and(|y| prediction.at(y, self.case)))
    }
    // Delta through both score paths. The mixed term is independent of
    // the point at which the two-variable truth table is differentiated.
    fn change(self, at: usize, [dx, dy]: [bool; 2]) -> bool {
        let b = self.at(at);
        let dxy = self.bad.count_ones() & 1 != 0;
        (dx & (b ^ self.at(at ^ 1))) ^ (dy & (b ^ self.at(at ^ 2))) ^ (dx & dy & dxy)
    }
    fn gain(self, at: usize, direction: [bool; 2]) -> i64 {
        if !self.change(at, direction) {
            0
        } else if self.at(at) {
            self.weight
        } else {
            -self.weight
        }
    }
}

use pixelflow_codegen::dag_attention::batch::{BIAS, Batch, masks as queries};
use pixelflow_codegen::packed::projection::{Masks, Parity, Signed};
use pixelflow_search::contraction::rows::updates::Prices;
type Direction = (usize, Option<usize>);

fn loss(f: &[Factor], p: &Masks) -> i64 {
    f.iter()
        .filter(|a| a.at(a.index(p)))
        .map(|a| a.weight)
        .try_fold(0i64, i64::checked_add)
        .expect("loss overflow")
}

/// Both objectives share a query basis. Equal supports have the same
/// gain. The two historical protocols break those ties differently.
enum Objective {
    Pullback,
    Nomination,
}
struct Supports {
    masks: Masks,
    bits: Vec<(usize, usize)>,
}
impl Supports {
    fn new(q: &Masks, objective: Objective) -> Self {
        Self::with_intercept(q, objective, BIAS)
    }
    fn with_intercept(q: &Masks, objective: Objective, bias: usize) -> Self {
        assert!(bias < q.rows());
        let mut unique = BTreeMap::new();
        for bit in 0..q.rows() {
            let mask = q.row(bit);
            let n = mask.iter().map(|x| x.count_ones() as usize).sum::<usize>();
            if n == 0 {
                continue;
            }
            match objective {
                Objective::Pullback => {
                    // Highest coordinate wins equal masks, including the intercept.
                    unique.insert(mask, (bit, if bit == bias { 0 } else { n }));
                }
                Objective::Nomination if n < q.cols() => {
                    unique.entry(mask).or_insert((bit, n));
                }
                Objective::Nomination => {}
            }
        }
        let bits: Vec<_> = unique.into_values().collect();
        assert!(!bits.is_empty(), "no distinguishing structural inputs");
        let masks = q.gather_rows(bits.iter().map(|&(bit, _)| bit));
        Self { masks, bits }
    }
}

/// The pair rows hold the mixed residual. Their indices stay stable
/// across flips, including when a previously active residual goes to zero.
struct Pullback<'a> {
    supports: &'a Supports,
    single: usize,
    pairs: BTreeMap<(usize, usize), usize>,
    live: Vec<bool>,
    credit: Vec<i64>,
    product: Signed<'a>,
}

impl<'a> Pullback<'a> {
    fn new(supports: &'a Supports, rows: usize, f: &[Factor], prices: Prices) -> Self {
        let pairs: BTreeMap<_, _> = f
            .iter()
            .filter_map(|a| a.y.map(|y| (a.x, y)))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .enumerate()
            .map(|(i, p)| (p, rows + i))
            .collect();
        let total = rows + pairs.len();
        let len = total
            .checked_mul(supports.masks.cols())
            .expect("credit shape");
        Self {
            supports,
            single: rows,
            pairs,
            live: vec![false; total],
            credit: vec![0; len],
            product: Signed::new(total, &supports.masks, prices),
        }
    }
    fn step(&mut self, f: &[Factor], p: &Masks) -> Option<(Direction, usize, i64)> {
        let cases = p.cols();
        assert_eq!(cases, self.supports.masks.cols());
        assert_eq!(p.rows(), self.single);
        self.credit.fill(0);
        self.live.fill(false);
        let mut add = |row: usize, case: usize, value: i64| {
            let cell = &mut self.credit[row * cases + case];
            *cell = cell.checked_add(value).expect("case credit overflow");
            self.live[row] |= value != 0;
        };
        for &a in f {
            let at = a.index(p);
            let gx = a.gain(at, [true, false]);
            add(a.x, a.case, gx);
            if let Some(y) = a.y {
                let gy = a.gain(at, [false, true]);
                add(y, a.case, gy);
                let mixed = a
                    .gain(at, [true, true])
                    .checked_sub(gx)
                    .and_then(|x| x.checked_sub(gy))
                    .expect("mixed credit overflow");
                add(self.pairs[&(a.x, y)], a.case, mixed);
            }
        }
        self.best_direction()
    }

    // Both intervention rows and matched path directions reduce signed
    // responses against the same packed incidence matrix.
    fn best_direction(&mut self) -> Option<(Direction, usize, i64)> {
        let schedule = self.product.replace(&self.credit);
        if std::env::var_os("PF_PATH_AUDIT").is_some() {
            eprintln!("FIT_BACKWARD {schedule:?}");
        }
        let mut best = None;
        let mut consider = |x: usize, y: Option<usize>, j: usize, gain: i64| {
            if gain <= 0 {
                return;
            }
            let (bit, priority) = self.supports.bits[j];
            let score = (gain, Reverse((y.is_some(), priority, bit, x, y)));
            if best.is_none_or(|b| b < score) {
                best = Some(score);
            }
        };
        for x in 0..self.single {
            if self.live[x] {
                for (j, &gain) in self.product.row(x).iter().enumerate() {
                    consider(x, None, j, gain);
                }
            }
        }
        for (&(x, y), &r) in &self.pairs {
            if !self.live[r] {
                continue;
            }
            let (a, b) = (self.product.row(x), self.product.row(y));
            for (j, &residual) in self.product.row(r).iter().enumerate() {
                let gain = a[j]
                    .checked_add(b[j])
                    .and_then(|v| v.checked_add(residual))
                    .expect("pair gain overflow");
                consider(x, Some(y), j, gain);
            }
        }
        best.map(|(gain, Reverse((_, _, bit, x, y)))| ((x, y), bit, gain))
    }
}

fn apply_direction(forward: &mut Parity<'_>, (x, y): Direction, bit: usize) {
    let edits = [(x, bit), (y.unwrap_or(x), bit)];
    let schedule = forward.toggle(&edits[..1 + usize::from(y.is_some())]);
    if std::env::var_os("PF_PATH_AUDIT").is_some() {
        eprintln!("FIT_FORWARD {schedule:?}");
    }
}

fn fit_columns(mut policy: Policy, q: &[Query], f: &[Factor], dir: &Path, label: &str) -> Policy {
    let rows: Vec<_> = policy.columns.keys().cloned().collect();
    let mut w = vec![Column::default(); rows.len()];
    let mut log = File::create_new(dir.join(format!("{label}.jsonl"))).unwrap();
    let basis = queries(q);
    let supports = Supports::new(&basis, Objective::Pullback);
    let prices = Prices::default();
    let mut forward = Parity::zero(rows.len(), &basis, prices);
    let mut backward = Pullback::new(&supports, rows.len(), f, prices);
    let start = loss(f, forward.result());
    let mut changes = 0;
    while let Some(((x, y), bit, gain)) = backward.step(f, forward.result()) {
        let before = loss(f, forward.result());
        w[x].flip(bit);
        if let Some(y) = y {
            w[y].flip(bit);
        }
        apply_direction(&mut forward, (x, y), bit);
        let after = loss(f, forward.result());
        assert_eq!(before - after, gain, "incorrect Boolean pullback");
        assert!(changes < 4096, "excessive coordinate updates");
        changes += 1;
        writeln!(log,"{}",json!({"x":rows[x],"y":y.map(|r|&rows[r]),"bit":bit,"gain":gain,"before":before,"after":after})).unwrap();
    }
    println!(
        "{label}: {} factors, {} updates, weighted errors {} -> {}",
        f.len(),
        changes,
        start,
        loss(f, forward.result())
    );
    for (dst, c) in policy.columns.values_mut().zip(w) {
        *dst = c;
    }
    policy.save(&dir.join(format!("{label}-unconstrained.json")));
    policy.fixed_caps = true;
    policy.save(&dir.join(format!("{label}.json")));
    policy
}

fn values(path: &Path) -> Vec<Value> {
    let raw = read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert!(raw.ends_with('\n'), "truncated timing record");
    raw.lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect()
}
fn read_samples(
    src: &Path,
    train: &BTreeMap<String, usize>,
    rows: &BTreeMap<String, usize>,
    rounds: usize,
    free: &BTreeSet<usize>,
) -> (Vec<Factor>, Vec<Factor>) {
    let constrained = free.len() != rows.len();
    let case = |v: &Value| train[v["case"].as_str().expect("training input")];
    let mut singles = vec![];
    let mut marginal = BTreeSet::new();
    for v in values(&src.join("trace.jsonl")) {
        if v["info"]["stage"] != "gradient" {
            continue;
        }
        assert_eq!(v["info"]["epoch"], 0);
        let x = rows[v["info"]["row"].as_str().unwrap()];
        if constrained {
            assert_eq!(v["info"]["mask"], json!([]), "different marginal context");
            assert_eq!(v["info"]["condition_home"], false);
        }
        marginal.insert(x);
        let i = case(&v);
        let ms: Option<[i128; 2]> = serde_json::from_value(v["median_fs"].clone()).unwrap();
        if let Some([a, b]) = ms {
            assert_eq!(v["gradient_fs"], json!(b - a));
            let weight = i64::try_from(1_000_000 * (a - b).abs() / a).unwrap();
            if weight > 20_000 {
                singles.push(Factor {
                    case: i,
                    x,
                    y: None,
                    bad: if b < a { 5 } else { 10 },
                    weight,
                });
            }
        }
    }
    assert_eq!(&marginal, free, "incomplete marginal coverage");
    let mut pairs = vec![];
    let mut coverage = BTreeSet::new();
    let mut groups = BTreeMap::new();
    let mut timed = 0;
    for v in values(&src.join("mixed-0.jsonl")) {
        let (x, y) = (
            rows[v["x"].as_str().unwrap()],
            rows[v["y"].as_str().unwrap()],
        );
        assert!(x < y && free.contains(&x) && free.contains(&y));
        if constrained {
            assert_eq!(v["home"], false, "different pair context");
        }
        coverage.insert((x, y));
        let key = (case(&v), x, y);
        let trial = super::super::factorial::Table {
            ids: serde_json::from_value(v["classes"].clone()).unwrap(),
            changed: serde_json::from_value(v["changed_outputs"].clone()).unwrap(),
            samples: serde_json::from_value(v["samples_ns"].clone()).unwrap(),
        };
        // Decimal sample reconstruction can round one femtosecond either
        // side of an integer boundary. Preserve the original integer decision.
        let t: Option<[i128; 4]> = serde_json::from_value(v["times_fs"].clone()).unwrap();
        let replay = trial.medians(rounds);
        assert_eq!(replay.is_some(), t.is_some(), "wrong cancellation");
        if let (Some(a), Some(b)) = (t, replay) {
            assert!(
                a.iter().zip(b).all(|(&x, y)| x.abs_diff(y) <= 1),
                "bad timing median"
            );
        }
        assert_eq!(json!(t.map_or(0, second::derivative)), v["cut_derivative"]);
        assert_eq!(json!(t.map(second::credit)), v["credit_ppm"]);
        if let Some(t) = t {
            timed += 1;
            let group = groups.entry(key).or_insert_with(Vec::new);
            assert_eq!(json!(group.len()), v["repeat"]);
            group.push(t);
        }
    }
    assert_eq!(coverage.len(), free.len() * (free.len() - 1) / 2);
    let mut confirmed = 0;
    for ((i, x, y), g) in groups {
        let [a, b, c, d] = g[0];
        let weight = i64::try_from(1_000_000 * (a - b - c + d).abs() / a).unwrap();
        assert_eq!(g.len(), if second::credit(g[0]) > 0 { 3 } else { 1 });
        if g.len() == 3 {
            let mut votes: Vec<_> = g.into_iter().map(second::credit).collect();
            votes.sort_unstable();
            if votes[1] > 0 {
                confirmed += 1;
                pairs.push(Factor {
                    case: i,
                    x,
                    y: Some(y),
                    bad: 7,
                    weight: votes[1].try_into().unwrap(),
                });
            }
            continue;
        }
        // Only confirmed joint wins propose two-column edits in matched
        // mode. A losing corner with another row off supplies no evidence
        // about the same change after the other row switches on.
        if constrained || weight <= 20_000 {
            continue;
        }
        // Retain both directions of a measurable threshold interaction.
        // A joint-only win needs the separate three-run check above.
        let cut = |better: bool| {
            g[0].iter().enumerate().fold(0u8, |v, (j, &t)| {
                let hit = if better {
                    100 * t < 98 * a
                } else {
                    100 * t > 102 * a
                };
                v | (u8::from(hit) << j)
            })
        };
        let win = cut(true);
        let lose = cut(false);
        for bad in [if win == 8 { 0 } else { win ^ 15 }, lose] {
            if bad.count_ones() % 2 != 0 {
                pairs.push(Factor {
                    case: i,
                    x,
                    y: Some(y),
                    bad,
                    weight,
                });
            }
        }
    }
    println!(
        "{} adjustable rows, {} pairs, {timed} timed quartets, {confirmed} confirmed joint-only wins",
        free.len(),
        coverage.len()
    );
    assert!(constrained || (!singles.is_empty() && !pairs.is_empty()));
    (singles, pairs)
}

pub fn learn(src: &Path, dir: &Path) {
    let setup: Value =
        serde_json::from_str(&read_to_string(src.join("setup.json")).unwrap()).unwrap();
    let constrained = setup["mode"] == "collect-matched";
    assert!(
        constrained || setup["mode"] == "attention",
        "wrong training protocol"
    );
    assert_eq!(setup["epochs"], 1);
    let base = super::super::factorial::checkpoint(&src.join("stock.tsv"));
    let revision = schema(&base);
    let packed = setup["packed_frames"] == true;
    if packed {
        assert_eq!(
            setup["frame_interactions"],
            json!(pixelflow_codegen::platform_frame_model().interaction_count()),
            "frame pricing changed"
        );
    }
    let mut suite = Corpus::new(
        revision,
        Suites {
            probes: true,
            packed,
        },
    );
    let indices: BTreeMap<_, _> = (0..suite.len())
        .map(|i| (suite.name(i).to_string(), i))
        .collect();
    let split = |key: &str| {
        setup[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| indices[s.as_str().unwrap()])
            .collect::<Vec<_>>()
    };
    let train = split("training");
    let valid = split("validation");
    let (expected_valid, expected_train): (Vec<_>, Vec<_>) =
        (0..suite.len()).partition(|&i| held_out(suite.name(i)));
    assert_eq!(train, expected_train, "training cases or order changed");
    assert_eq!(valid, expected_valid, "validation cases or order changed");
    let cases = train
        .iter()
        .enumerate()
        .map(|(j, &i)| (suite.name(i).to_string(), j))
        .collect();
    let q: Vec<_> = train.iter().map(|&i| suite.query(i)).collect();
    let alt = super::super::factorial::checkpoint(&src.join("proposal-0.tsv"));
    let policy = Policy::new(&base, &alt);
    let policy = if packed {
        policy.with_frame_prior()
    } else {
        policy
    };
    let rows: BTreeMap<_, _> = policy
        .columns
        .keys()
        .cloned()
        .enumerate()
        .map(|(i, s)| (s, i))
        .collect();
    let eligible = setup["eligible"]
        .as_object()
        .expect("missing decision census");
    assert_eq!(eligible.len(), rows.len(), "incomplete decision census");
    assert!(
        rows.keys().all(|r| eligible.contains_key(r)),
        "unknown decision in census"
    );
    let free: BTreeSet<_> = rows
        .iter()
        .filter_map(|(r, &i)| {
            (!constrained || !pixelflow_pipeline::dag_attention::budget(r)).then_some(i)
        })
        .collect();
    if constrained {
        let done: Value = serde_json::from_str(
            &read_to_string(src.join("collected.json")).expect("incomplete matched collection"),
        )
        .unwrap();
        assert_eq!(
            done["free"],
            json!(
                rows.iter()
                    .filter(|(_, i)| free.contains(*i))
                    .map(|(r, _)| r)
                    .collect::<Vec<_>>()
            )
        );
        assert!(policy.fixed_caps && setup["coin_denominator"].is_null());
        for (&k, w) in &base {
            if pixelflow_pipeline::dag_attention::budget(k.0) {
                assert_eq!(alt[&k], *w, "budget changed during training");
            }
        }
    }
    let (mut unary, pairs) = read_samples(
        src,
        &cases,
        &rows,
        setup["rounds"].as_u64().unwrap() as usize,
        &free,
    );
    create_dir(dir).expect("new fit directory");
    std::fs::write(dir.join("training.json"),serde_json::to_vec(&json!({"queries":q,"index":cases,"rows":rows,
        "unary":unary.iter().map(describe).collect::<Vec<_>>(),"mixed":pairs.iter().map(describe).collect::<Vec<_>>() })).unwrap()).unwrap();
    if constrained {
        unary.extend(pairs);
        return matched::fit(
            policy,
            matched::Data {
                queries: &q,
                factors: &unary,
                train: &train,
                valid: &valid,
            },
            matched::Session {
                dir,
                suite: &mut suite,
                seed: setup["seed"].as_u64().unwrap(),
                rounds: setup["rounds"].as_u64().unwrap() as usize,
            },
        );
    }
    let first = fit_columns(policy.clone(), &q, &unary, dir, "marginal");
    unary.extend(pairs);
    let second = fit_columns(policy, &q, &unary, dir, "dag");
    let mut blind = second.clone();
    for c in blind.columns.values_mut() {
        c.bits = [0; 8];
    }
    blind.save(&dir.join("blind.json"));
    let mut plain = second.clone();
    plain.live_keys = false;
    plain.save(&dir.join("without-live.json"));
    let mut check = File::create_new(dir.join("validation.jsonl")).unwrap();
    let vq: Vec<_> = valid.iter().map(|&i| suite.query(i)).collect();
    let validation = Batch::new(&vq);
    let mut projection = validation.projector(first.columns.len(), Prices::default());
    for (label, candidate) in [("marginal", first), ("dag", second), ("blind", blind)] {
        let mut sum = 0i128;
        let bind = projection.project(&candidate);
        for (case, &i) in valid.iter().enumerate() {
            let model = bind(case, platform_search_model());
            let cmp = suite.pair(
                i,
                [platform_search_model(), &model],
                (i as u64 + 3) * 117,
                24,
            );
            let delta = if cmp.identical {
                0
            } else {
                let [a, b] = cmp.samples.each_ref().map(|v| fs_median(v));
                1_000_000 * (b - a) / a
            };
            sum += delta;
            writeln!(check,"{}",json!({"model":label,"case":suite.name(i),"same":cmp.identical,"ppm":delta,"samples_ns":cmp.samples})).unwrap();
        }
        println!(
            "{label} fixed validation mean {} ppm vs stock",
            sum / valid.len() as i128
        );
    }
}
fn describe(a: &Factor) -> Value {
    json!([a.case, a.x, a.y, a.bad, a.weight])
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mixed_pullback_matches_every_boolean_truth_table() {
        for bad in 0..16 {
            let f = Factor {
                case: 0,
                x: 0,
                y: Some(1),
                bad,
                weight: 9,
            };
            for i in 0..4 {
                for flip in 0..4 {
                    assert_eq!(
                        f.change(i, [flip & 1 != 0, flip & 2 != 0]),
                        f.at(i) ^ f.at(i ^ flip)
                    );
                }
            }
        }
    }
    #[test]
    fn packed_pullback_crosses_decision_and_case_word_boundaries() {
        const WORD: usize = u64::BITS as usize;
        let last = 2 * WORD;
        let mut q = vec![[0; 8]; WORD + 1];
        q[WORD][0] = 1;

        let a = Factor {
            case: WORD,
            x: 0,
            y: Some(last),
            bad: 7,
            weight: 5,
        };
        let b = Factor {
            case: 0,
            bad: 14,
            weight: 9,
            ..a
        };
        let basis = queries(&q);
        let supports = Supports::new(&basis, Objective::Pullback);
        let mut forward = Parity::zero(last + 1, &basis, Prices::default());
        let mut backward = Pullback::new(&supports, last + 1, &[a, b], Prices::default());
        let initial = loss(&[a, b], forward.result());
        assert_eq!(
            backward.step(&[a, b], forward.result()),
            Some(((0, Some(last)), 0, 5))
        );
        forward.toggle(&[(last, 0)]);
        assert_eq!(a.index(forward.result()), 2);
        assert_eq!(b.index(forward.result()), 0);
        forward.toggle(&[(0, 0)]);
        assert_eq!(initial - loss(&[a, b], forward.result()), 5);
    }

    #[test]
    fn kernel_specific_pair_is_invisible_to_both_marginals() {
        let mut q = [[0; 8]; 2];
        q[0][2] = 8;
        let a = Factor {
            case: 0,
            x: 0,
            y: Some(1),
            bad: 7,
            weight: 5,
        };
        let b = Factor {
            case: 1,
            bad: 14,
            weight: 9,
            ..a
        };
        let basis = queries(&q);
        let supports = Supports::new(&basis, Objective::Pullback);
        let forward = Parity::zero(2, &basis, Prices::default());
        let mut backward = Pullback::new(&supports, 2, &[a, b], Prices::default());
        assert_eq!(
            backward.step(&[a, b], forward.result()),
            Some(((0, Some(1)), 131, 5))
        );
    }
}
