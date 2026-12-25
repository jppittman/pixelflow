//! Fit the binary attention map from matched terminal measurements. Each
//! sample stays attached to its own source query through the backward pass.
use super::*;
mod matched;
use pixelflow_pipeline::dag_attention::{Column, Policy, Query, support};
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
    fn index(self, prediction: &Predictions) -> usize {
        usize::from(prediction.at(self.case, self.x))
            + 2 * usize::from(self.y.is_some_and(|y| prediction.at(self.case, y)))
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

const WORD: usize = u64::BITS as usize;

fn pack(len: usize, bit: impl Fn(usize) -> bool) -> Vec<u64> {
    let mut words = vec![0; len.div_ceil(WORD)];
    for i in 0..len {
        words[i / WORD] |= u64::from(bit(i)) << (i % WORD);
    }
    words
}

// Store a dense case × decision matrix, with no padding between cases.
struct Predictions {
    cases: usize,
    rows: usize,
    bits: Vec<u64>,
}
impl Predictions {
    fn at(&self, case: usize, row: usize) -> bool {
        assert!(
            case < self.cases && row < self.rows,
            "invalid prediction coordinate"
        );
        let i = case * self.rows + row;
        self.bits[i / WORD] >> (i % WORD) & 1 != 0
    }
}

fn predict(q: &[Query], w: &[Column]) -> Predictions {
    let rows = w.len();
    let cases = q.len();
    let len = cases
        .checked_mul(rows)
        .expect("prediction matrix too large");
    Predictions {
        cases,
        rows,
        bits: pack(len, |i| w[i % rows].score(q[i / rows])),
    }
}
fn loss(f: &[Factor], p: &Predictions) -> i64 {
    f.iter()
        .filter(|a| a.at(a.index(p)))
        .map(|a| a.weight)
        .sum()
}
type Direction = (usize, Option<usize>);

// Contract sparse factors into row gains. The interaction residual for a
// simultaneous update is the joint gain less both single gains. Only try
// directions supported by an observed interaction. No per-weight execution.
fn step(f: &[Factor], p: &Predictions, q: &[Query]) -> Option<(Direction, usize, i64)> {
    assert_eq!(p.cases, q.len());
    let mut single = vec![vec![0i64; q.len()]; p.rows];
    let mut mixed = BTreeMap::new();
    for &a in f {
        let i = a.case;
        let at = a.index(p);
        let gx = a.gain(at, [true, false]);
        single[a.x][i] += gx;
        if let Some(y) = a.y {
            let gy = a.gain(at, [false, true]);
            single[y][i] += gy;
            let r = a.gain(at, [true, true]) - gx - gy;
            if r != 0 {
                mixed.entry((a.x, y)).or_insert_with(|| vec![0i64; q.len()])[i] += r;
            }
        }
    }
    // Equal query support implies identical gain for this training split.
    // Prefer the intercept on a complete tie, then the sparsest support.
    let mut masks = BTreeMap::new();
    for bit in (0..=512).rev() {
        let cases = pack(q.len(), |i| support(q[i], bit));
        if cases.iter().any(|&word| word != 0) {
            masks.entry(cases).or_insert(bit);
        }
    }
    let mut best = None;
    for (cases, bit) in masks {
        let mut idx = vec![];
        for (i, mut word) in cases.into_iter().enumerate() {
            while word != 0 {
                idx.push(i * WORD + word.trailing_zeros() as usize);
                word &= word - 1;
            }
        }
        let priority = if bit == 512 { 0 } else { idx.len() };
        let dot = |v: &[i64]| idx.iter().map(|&i| v[i]).sum::<i64>();
        let gains: Vec<_> = single.iter().map(|v| dot(v)).collect();
        let mut consider = |x: usize, y: Option<usize>, gain: i64| {
            let score = (gain, Reverse((y.is_some(), priority, bit, x, y)));
            if gain > 0 && best.is_none_or(|b| b < score) {
                best = Some(score);
            }
        };
        for (x, &gain) in gains.iter().enumerate() {
            consider(x, None, gain);
        }
        for (&(x, y), r) in &mixed {
            consider(x, Some(y), gains[x] + gains[y] + dot(r));
        }
    }
    best.map(|(gain, Reverse((_, _, bit, x, y)))| ((x, y), bit, gain))
}

fn fit_columns(mut policy: Policy, q: &[Query], f: &[Factor], dir: &Path, label: &str) -> Policy {
    let rows: Vec<_> = policy.columns.keys().cloned().collect();
    let mut w = vec![Column::default(); rows.len()];
    let mut log = File::create_new(dir.join(format!("{label}.jsonl"))).unwrap();
    let mut p = predict(q, &w);
    let start = loss(f, &p);
    let mut changes = 0;
    while let Some(((x, y), bit, gain)) = step(f, &p, q) {
        let before = loss(f, &p);
        w[x].flip(bit);
        if let Some(y) = y {
            w[y].flip(bit);
        }
        p = predict(q, &w);
        let after = loss(f, &p);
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
        loss(f, &p)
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
    for (label, candidate) in [("marginal", first), ("dag", second), ("blind", blind)] {
        let mut sum = 0i128;
        for &i in &valid {
            let model = candidate.bind(suite.query(i));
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
        let last = 2 * WORD;
        let mut q = vec![[0; 8]; WORD + 1];
        q[WORD][0] = 1;
        let mut w = vec![Column::default(); last + 1];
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
        let p = predict(&q, &w);
        assert_eq!(step(&[a, b], &p, &q), Some(((0, Some(last)), 0, 5)));
        w[last].flip(0);
        let next = predict(&q, &w);
        assert_eq!(a.index(&next), 2);
        assert_eq!(b.index(&next), 0);
        w[0].flip(0);
        assert_eq!(loss(&[a, b], &p) - loss(&[a, b], &predict(&q, &w)), 5);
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
        let w = [Column::default(); 2];
        assert_eq!(
            step(&[a, b], &predict(&q, &w), &q),
            Some(((0, Some(1)), 131, 5))
        );
    }
}
