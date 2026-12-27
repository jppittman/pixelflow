//! Online pair projection over the same proposal as the marginal estimator.
//! A bit is one entire row, shared across all uses in a compiled program.
use super::*;
use crate::joint::factorial;
use std::cmp::Reverse;

type Edge = (Row, Row);
struct Quartet {
    edge: Edge,
    case: usize,
    repeat: usize,
}
const SCALE: i128 = 1_000_000;
const MARGIN: i128 = 20_000;
const REPEATS: usize = 3;

/// Four Boolean cuts at the same relative margin, one per reference cost.
/// Bit j of the XOR is Dxy [time < (1 - margin) * time_j].
pub(super) fn derivative(t: [i128; 4]) -> u8 {
    t.into_iter().fold(0, |parity, cost| {
        let mask = t.iter().enumerate().fold(0, |bits, (j, &reference)| {
            bits | (u8::from(SCALE * cost < (SCALE - MARGIN) * reference) << j)
        });
        parity ^ mask
    })
}

/// Credit only a joint improvement over the best of all three competitors.
/// The signed contrast distinguishes synergy from two additive savings.
pub(super) fn credit(t: [i128; 4]) -> i128 {
    let [a, b, c, d] = t;
    assert!(t.iter().all(|&v| v > 0));
    // Use the incumbent as the common cut. With one winning marginal
    // and a winning joint arm the Boolean improvement is already visible
    // at first order. The other cuts are logged for sensitivity analysis.
    if derivative(t) & 1 == 0 || SCALE * (a - b - c + d) >= -MARGIN * a {
        return 0;
    }
    let best = a.min(b).min(c);
    if SCALE * d < (SCALE - MARGIN) * best {
        SCALE * (best - d) / best
    } else {
        0
    }
}

fn apply(table: &mut Coefficients, proposal: &Coefficients, (x, y): Edge) {
    for (&key, value) in table.iter_mut() {
        if key.0 == x || key.0 == y {
            *value = proposal[&key];
        }
    }
}

pub(super) struct Step<'a> {
    pub dir: &'a Path,
    pub epoch: usize,
    pub train: &'a [usize],
    pub rows: &'a [Row],
    pub pool: &'a BTreeMap<Row, Vec<usize>>,
    pub deps: &'a Dependencies,
    pub changed: &'a BTreeSet<(Row, usize)>,
    pub cases: usize,
    pub current: &'a Coefficients,
    pub alt: &'a Coefficients,
    pub conditional: bool,
}

impl Step<'_> {
    fn quartet(
        &self,
        lab: &mut Lab,
        Quartet {
            edge,
            case: i,
            repeat,
        }: Quartet,
        rng: &mut Rng,
        log: &mut File,
    ) -> Option<i128> {
        let (x, y) = edge;
        let home = self.conditional
            && [x, y].contains(&"allocation.move_order")
            && ![x, y].contains(&"allocation.reuse");
        let seed = rng.next() >> 7;
        if let Some((line, v)) = lab.replay.quartet(self.epoch) {
            assert_eq!(v["x"], x);
            assert_eq!(v["y"], y);
            assert_eq!(v["case"], lab.suite.name(i));
            assert_eq!(v["repeat"], repeat);
            assert_eq!(v["home"], home);
            assert_eq!(v["seed"], seed);
            let t: Option<[i128; 4]> = serde_json::from_value(v["times_fs"].clone()).unwrap();
            assert_eq!(v["cut_derivative"], t.map_or(0, derivative));
            assert_eq!(v["credit_ppm"], json!(t.map(credit)));
            writeln!(log, "{line}").unwrap();
            return t.map(credit);
        }
        let traces = [(); 4].map(|_| Arc::new(Mutex::new(Seen::new())));
        let models = [0, 1, 2, 3].map(|bits| {
            let mut table = self.current.clone();
            if home {
                *table.get_mut(&("allocation.reuse", "home")).unwrap() = 2;
            }
            for (&key, value) in &mut table {
                if (key.0 == x && bits & 1 != 0) || (key.0 == y && bits & 2 != 0) {
                    *value = self.alt[&key];
                }
            }
            lab.arm(i, &table, traces[bits].clone())
        });
        let (slot, k) = lab.suite.locate(i);
        let table = lab.suite.0[slot].four(k, models.each_ref(), seed, lab.rounds);
        let times = table.medians(lab.rounds);
        let visits = traces.map(|t| t.lock().unwrap().clone());
        assert!(visits.iter().all(|v| !v.is_empty()), "empty decision trace");
        let active = |r: Row| visits.each_ref().map(|v| v.contains_key(r));
        let reach: Vec<_> = self
            .rows
            .iter()
            .copied()
            .filter(|&r| factorial::mixed(active(r)))
            .collect();
        let hits = [active(x), active(y)];
        if times.is_some() {
            assert!(
                hits.iter().all(|h| h.contains(&true)),
                "unobserved influence {edge:?}"
            );
        }
        let reward = times.map(credit);
        writeln!(
            log,
            "{}",
            json!({"x":x,"y":y,"case":lab.suite.name(i),"repeat":repeat,
            "seed":seed,"home":home,"hits":hits,"mixed_reach":reach,"classes":table.ids,
            "changed_outputs":table.changed,"samples_ns":table.samples,"times_fs":times,
            "contrast_fs":times.map_or(0,|[a,b,c,d]|a-b-c+d),
            "cut_derivative":times.map_or(0,derivative),"credit_ppm":reward})
        )
        .unwrap();
        reward
    }

    pub(super) fn discover(&self, lab: &mut Lab, rng: &mut Rng) -> Vec<(i128, Edge)> {
        let mut log =
            File::create_new(self.dir.join(format!("mixed-{}.jsonl", self.epoch))).unwrap();
        let mut rank = vec![];
        let mut count = 0;
        for (p, &x) in self.rows.iter().enumerate() {
            for &y in &self.rows[p + 1..] {
                let edge = (x, y);
                let mut inputs: Vec<_> = self.pool[x]
                    .iter()
                    .copied()
                    .filter(|i| self.pool[y].contains(i))
                    .collect();
                if inputs.is_empty() {
                    // A row can enable a second row that was absent at the census.
                    if [x, y].contains(&"runs.height") {
                        inputs = self.pool["runs.height"].clone();
                    } else {
                        inputs.extend_from_slice(&self.pool[x]);
                        inputs.extend_from_slice(&self.pool[y]);
                    }
                }
                assert!(!inputs.is_empty(), "no observations for {edge:?}");
                // An enabling edit may expose y only outside the census
                // intersection. Keep suite-specific legality restrictions.
                for &i in self.pool[x].iter().chain(&self.pool[y]) {
                    if self.deps.signal((x, ""), (y, ""), i).is_some()
                        && !inputs.contains(&i)
                        && (![x, y].contains(&"runs.height")
                            || self.pool["runs.height"].contains(&i))
                    {
                        inputs.push(i);
                    }
                }
                rng.shuffle(&mut inputs);
                // Prefer evidence of influence in either direction, including losses.
                inputs.sort_by_key(|&i| {
                    Reverse((
                        self.deps.signal((x, ""), (y, ""), i),
                        [x, y]
                            .iter()
                            .filter(|&&r| self.changed.contains(&(r, i)))
                            .count(),
                    ))
                });
                let mut score = 0;
                for (pos, &i) in inputs.iter().take(self.cases).enumerate() {
                    let result = self.quartet(
                        lab,
                        Quartet {
                            edge,
                            case: i,
                            repeat: 0,
                        },
                        rng,
                        &mut log,
                    );
                    if pos == 0
                        && result.is_none()
                        && self.deps.signal((x, ""), (y, ""), i).is_none()
                    {
                        break;
                    }
                    if result.is_some_and(|v| v > 0) {
                        let mut votes = [0; REPEATS];
                        votes[0] = result.unwrap();
                        for (n, vote) in votes.iter_mut().enumerate().skip(1) {
                            *vote = self
                                .quartet(
                                    lab,
                                    Quartet {
                                        edge,
                                        case: i,
                                        repeat: n,
                                    },
                                    rng,
                                    &mut log,
                                )
                                .expect("nonrepeatable quartet");
                        }
                        votes.sort_unstable();
                        score += votes[REPEATS / 2];
                    }
                }
                if score > 0 {
                    rank.push((score, edge));
                }
                count += 1;
                if count % 250 == 0 {
                    println!(
                        "Epoch {} scanned {count} pairs, {} proposals",
                        self.epoch,
                        rank.len()
                    );
                }
            }
        }
        assert_eq!(count, self.rows.len() * (self.rows.len() - 1) / 2);
        log.sync_all().unwrap();
        rank.sort_by_key(|&(gain, edge)| (Reverse(gain), edge));
        rank
    }

    fn loss(&self, lab: &mut Lab, candidate: &Coefficients, label: &str, rng: &mut Rng) -> i128 {
        let mut total = 0;
        for &i in self.train {
            let t = lab.trial(
                i,
                [self.current, candidate],
                Measurement {
                    seed: rng.next(),
                    rounds: lab.rounds,
                    info: json!({"stage":"joint","epoch":self.epoch,"proposal":label}),
                },
            );
            if let Some([a, b]) = t.times {
                total += SCALE * (b - a) / a;
            }
        }
        total
    }

    /// Reprice each tentative addition against the whole training split.
    /// Interactions sharing a row may coexist because all use the same two endpoints.
    pub fn project(&self, lab: &mut Lab, singles: &Coefficients, rng: &mut Rng) -> Coefficients {
        let ranked = self.discover(lab, rng);
        let mut pairs = self.current.clone();
        let mut best = 0;
        let mut updates = vec![];
        for (n, &(score, edge)) in ranked.iter().enumerate() {
            let mut next = pairs.clone();
            apply(&mut next, self.alt, edge);
            if next == pairs {
                updates.push(json!({"edge":edge,"score":score,"status":"already covered"}));
                continue;
            }
            let loss = self.loss(lab, &next, &format!("add-{n}"), rng);
            let accepted = loss < best - MARGIN;
            if accepted {
                pairs = next;
                best = loss;
            }
            updates.push(json!({"edge":edge,"score":score,"loss":loss,"accepted":accepted}));
        }
        let mut joint = singles.clone();
        for (&key, value) in &mut joint {
            if pairs[&key] != self.current[&key] {
                *value = pairs[&key];
            }
        }
        let mut winner = "incumbent";
        let mut loss = 0;
        let mut chosen = self.current;
        let mut losses = BTreeMap::new();
        for (name, table) in [
            ("singles", singles),
            ("pairs", &pairs),
            ("combined", &joint),
        ] {
            write_table(&self.dir.join(format!("{name}-{}.tsv", self.epoch)), table);
            let cost = self.loss(lab, table, name, rng);
            losses.insert(name, cost);
            if cost < loss {
                winner = name;
                chosen = table;
                loss = cost;
            }
        }
        let report = json!({"edges":updates,"training_sum_ppm":losses,"winner":winner,
            "margin_ppm":MARGIN,"repeats":REPEATS});
        writeln!(
            File::create_new(self.dir.join(format!("projection-{}.json", self.epoch))).unwrap(),
            "{report}"
        )
        .unwrap();
        println!("Epoch {} {report}", self.epoch);
        chosen.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn comparator_bits_are_mixed_boolean_derivatives() {
        for mut code in 0..625 {
            let t = [(); 4].map(|_| {
                let value = [89, 97, 98, 100, 110][code % 5];
                code /= 5;
                value
            });
            for j in 0..4 {
                let [a, b, c, d] = t.map(|v| v * 100 < 98 * t[j]);
                let dx0 = a ^ b;
                let dx1 = c ^ d;
                assert_eq!(derivative(t) & (1 << j) != 0, dx0 ^ dx1);
            }
            assert_eq!(credit(t), credit([t[0], t[2], t[1], t[3]]));
        }
    }

    #[test]
    fn overlapping_edges_share_a_single_row_selector() {
        let mut combined = platform_search_model().coefficients();
        let rows: Vec<_> = combined
            .keys()
            .map(|k| k.0)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let target = proposal(&combined, &rows, &mut Rng(19));
        let mut other = combined.clone();
        for pair in rows.windows(2) {
            apply(&mut combined, &target, (pair[0], pair[1]));
        }
        for pair in rows.windows(2).rev() {
            apply(&mut other, &target, (pair[1], pair[0]));
        }
        assert_eq!(combined, target);
        assert_eq!(other, target);
        install(&combined);
    }

    #[test]
    fn both_changes_can_win_when_neither_single_can() {
        let costs = [100, 120, 100, 70];
        assert_ne!(derivative(costs), 0);
        assert_eq!(credit(costs), 300_000);
        assert_eq!(credit([100, 80, 90, 70]), 0, "additive savings");
        // This has a large negative signed contrast, but the same two
        // corners win the threshold as in a purely single-row decision.
        assert_eq!(derivative([100, 90, 110, 60]) & 1, 0);
        assert_eq!(credit([100, 90, 110, 60]), 0);
        assert_eq!(credit([100, 200, 100, 100]), 0, "undoing harm");
        assert_eq!(credit([100, 120, 120, 100]), 0, "diagonal cancellation");
    }
}
