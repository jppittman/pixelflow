//! Fit two directions together, including the response of all later
//! decisions to each local edit. The rest of the current policy stays fixed.
use super::*;
use crate::joint::factorial::{Table, classes};
use census::Case;

#[derive(Serialize, Clone)]
struct Direction {
    row: String,
    scope: String,
    key: Option<Key>,
    complement: bool,
}
impl Direction {
    fn toggle(&self, p: &mut Local) {
        let same = |g: &Gate| g.row == self.row && g.scope == self.scope;
        let i = p.gates.iter().position(same).unwrap_or_else(|| {
            p.gates.push(Gate {
                row: self.row.clone(),
                scope: self.scope.clone(),
                bias: false,
                keys: vec![],
            });
            p.gates.len() - 1
        });
        let g = &mut p.gates[i];
        assert!(!self.complement || self.key.is_some(), "static complement");
        g.bias ^= self.complement;
        if let Some(k) = &self.key {
            if let Some(j) = g.keys.iter().position(|v| v == k) {
                g.keys.remove(j);
            } else {
                g.keys.push(k.clone());
            }
        } else {
            g.bias ^= true;
        }
        if !g.bias && g.keys.is_empty() {
            p.gates.remove(i);
        }
    }
}
#[derive(Clone, Copy)]
enum Mode {
    Static(usize),
    Local(usize),
}
struct Support {
    row: String,
    // Gate candidates use structural variation only. No timings or validation
    // programs enter the dictionary or the selection of training contexts.
    keys: Vec<(String, Key, BTreeSet<usize>)>,
}
impl Support {
    fn new(row: &str, cases: &[Case]) -> Self {
        let mut counts = BTreeMap::<(String, Key), BTreeSet<usize>>::new();
        for (i, c) in cases.iter().enumerate() {
            if !c.visits.counts.contains_key(row) {
                continue;
            }
            for &scope in Local::scopes(row) {
                if let Some(keys) = c.keys.get(scope) {
                    for (k, _) in keys {
                        counts
                            .entry((scope.into(), k.clone()))
                            .or_default()
                            .insert(i);
                    }
                }
            }
        }
        let mut keys: Vec<_> = counts.into_iter().map(|((s, k), v)| (s, k, v)).collect();
        let touched = cases
            .iter()
            .filter(|c| c.visits.counts.contains_key(row))
            .count();
        keys.sort_by_key(|(_, k, v)| (Reverse(v.len() * (touched - v.len() + 1)), k.path.len()));
        Self {
            row: row.to_owned(),
            keys,
        }
    }
    fn pick(&self, mode: Mode) -> (Direction, BTreeSet<usize>) {
        let n = match mode {
            Mode::Static(pass) | Mode::Local(pass) => pass,
        };
        let (scope, key, cases) = &self.keys[n % self.keys.len()];
        let selected = cases.clone();
        let conditional = matches!(mode, Mode::Local(_));
        (
            Direction {
                row: self.row.clone(),
                scope: scope.clone(),
                key: conditional.then(|| key.clone()),
                complement: matches!(mode, Mode::Local(1)),
            },
            selected,
        )
    }
}

struct Plan {
    axes: [Direction; 2],
    inputs: Vec<usize>,
}
fn plans(inputs: &[Support], mode: Mode, seed: u64) -> Vec<Plan> {
    let mut rng = Rng(seed);
    let mut jobs = vec![];
    let mut todo: Vec<_> = inputs
        .iter()
        .filter(|k| !k.keys.is_empty())
        .map(|k| k.pick(mode))
        .collect();
    rng.shuffle(&mut todo);
    todo.sort_by_key(|(_, set)| Reverse(set.len()));
    while let Some((x, a)) = todo.pop() {
        let partners: Vec<_> = todo
            .iter()
            .enumerate()
            .filter(|(_, (_, b))| !a.is_disjoint(b))
            .map(|(j, _)| j)
            .collect();
        let (y, b) = if partners.is_empty() {
            // A sparse row still receives a complete contrast. Pick the
            // second axis from a different trained row where possible.
            inputs
                .iter()
                .filter(|s| s.row != x.row && !s.keys.is_empty())
                .map(|s| s.pick(mode))
                .max_by_key(|(_, b)| a.intersection(b).count())
                .expect("no second row")
        } else {
            todo.remove(partners[rng.next() as usize % partners.len()])
        };
        let mut common: Vec<_> = a.intersection(&b).copied().collect();
        rng.shuffle(&mut common);
        let mut rest: Vec<_> = a.symmetric_difference(&b).copied().collect();
        rng.shuffle(&mut rest);
        let mut chosen = common;
        chosen.extend(rest);
        chosen.truncate(5);
        assert!(!chosen.is_empty());
        jobs.push(Plan {
            axes: [x, y],
            inputs: chosen,
        });
    }
    jobs
}

struct Lab<'a> {
    job: Job<'a>,
    sources: Vec<Source>,
    aux: Corpus,
    clock: BenchSession,
}
const ROUNDS: usize = 24;
#[derive(Serialize)]
struct Outcome {
    ids: [usize; 4],
    charged: Vec<Value>,
    seen: [census::Visit; 4],
    clocks: [Vec<i128>; 4],
    changes: [usize; 4],
    cost: [i64; 4],
}
impl Lab<'_> {
    fn trial(&mut self, case: &Case, policy: &[Local; 4], seed: u64) -> Outcome {
        let seen: [_; 4] = std::array::from_fn(|_| Arc::new(Mutex::new(census::Visit::default())));
        let i = case.index;
        let models: [_; 4] = std::array::from_fn(|k| {
            let p = policy[k].clone();
            let m = if case.auxiliary {
                census::at(p, self.aux.prior(i))
            } else {
                p
            };
            census::observe(m.model(), seen[k].clone())
        });
        let mut charged = vec![];
        let mut table = if case.auxiliary {
            let (s, j) = self.aux.locate(i);
            assert_eq!(case.name, self.aux.name(i));
            self.aux.0[s].four(j, models.each_ref(), seed, ROUNDS)
        } else {
            let src = &self.sources[i];
            assert_eq!(src.name, case.name);
            let corners = models.each_ref().map(|m| self.job.compile(src, m));
            let ids = classes(&corners, |a, b| a.image == b.image);
            charged = corners.iter().map(|c| c.log.clone()).collect();
            if ids == [0; 4] {
                Table::cancelled(ids, [0; 4])
            } else {
                let run = self
                    .clock
                    .interleave_checked(
                        corners.iter().map(|p| p.t.arm(&p.model)),
                        &corners.each_ref().map(|p| p.image.as_slice()),
                        Trial {
                            seed,
                            rounds: ROUNDS,
                            shape: SHAPE,
                        },
                    )
                    .expect("time full four-way programs");
                let result = Table::lattice(run);
                assert_eq!(result.ids, ids);
                result
            }
        };
        let ids = table.ids;
        // The older factorial harness skips clocks on a cancelling mixed
        // effect. Such a table can still have a nonzero first derivative.
        if ids != [0; 4] && table.samples.iter().all(Vec::is_empty) {
            assert!(case.auxiliary);
            let k = ids.iter().position(|&n| n != 0).unwrap();
            assert!(
                ids.iter().all(|&n| n == 0 || n == k),
                "unexpected cancellation"
            );
            let pair = self.aux.pair(i, [&models[0], &models[k]], seed, ROUNDS);
            assert!(!pair.identical, "missing main contrast");
            // Store every actual timing only once, in the representative arm.
            let [a, b] = pair.samples;
            table.samples[0] = a;
            table.samples[k] = b;
        }
        let clocks = table
            .samples
            .map(|s| s.into_iter().map(|v| fs_median(&[v])).collect::<Vec<_>>());
        let cost = if ids == [0; 4] {
            [0; 4]
        } else {
            let t = ids.map(|id| {
                let mut a: Vec<_> = (0..4)
                    .filter(|&k| ids[k] == id)
                    .flat_map(|k| clocks[k].iter().copied())
                    .collect();
                assert!(
                    a.len() >= ROUNDS && a.len().is_multiple_of(ROUNDS),
                    "incomplete clocks"
                );
                a.sort_unstable();
                a[a.len() / 2] + a[a.len() / 2 - 1]
            });
            let best = *t.iter().min().unwrap();
            assert!(best > 0);
            t.map(|v| i64::try_from((v - best) * 1_000_000 / best).expect("regret overflow"))
        };
        Outcome {
            ids,
            charged,
            seen: seen.map(|x| std::mem::take(&mut *x.lock().unwrap())),
            clocks,
            changes: table.changed,
            cost,
        }
    }
}

// Differentiate the one-hot loss table in GF(2), then contract with
// measured integer regret. Product response includes simultaneous flips.
fn gains(cost: [i64; 4]) -> [i64; 4] {
    std::array::from_fn(|i| {
        let mut gain = 0;
        for (j, &weight) in cost.iter().enumerate() {
            let f = Factor {
                case: 0,
                x: 0,
                y: Some(1),
                bad: 1 << j,
                weight,
            };
            gain += f.gain(0, [i & 1 != 0, i & 2 != 0]);
        }
        assert_eq!(gain, cost[0] - cost[i], "incorrect Boolean pullback");
        gain
    })
}
impl Plan {
    fn train(&self, p: &mut Local, bank: &mut Batch<'_>) {
        let alternatives = std::array::from_fn(|k| {
            let mut trial = p.clone();
            for (j, axis) in self.axes.iter().enumerate() {
                if k & (1 << j) != 0 {
                    axis.toggle(&mut trial);
                }
            }
            trial
        });
        let mut scores = [0i64; 4];
        let mut visited = [0usize; 2];
        for &i in &self.inputs {
            let c = &bank.cases[i];
            let seed = bank.next;
            bank.next += 1;
            let result = bank.lab.trial(c, &alternatives, seed);
            let change = gains(result.cost);
            for j in 0..4 {
                scores[j] = scores[j].checked_add(change[j]).unwrap();
            }
            for (axis, count) in self.axes.iter().zip(&mut visited) {
                let row = axis.row.as_str();
                if result.seen.iter().any(|v| v.changed.contains_key(row)) {
                    *count += 1;
                }
            }
            writeln!(
                bank.out,
                "{}",
                json!({"seed":seed,"name":c.name,"axes":self.axes,"result":result,"gain":change})
            )
            .unwrap();
        }
        let winner = (0..4)
            .min_by_key(|&k| (Reverse(scores[k]), k.count_ones(), k))
            .unwrap();
        *p = alternatives[winner].clone();
        writeln!(
            bank.out,
            "{}",
            json!({"update":winner,"gains":scores,"axes":self.axes,"changed_weights":visited,
            "mixed_gain":scores[3]-scores[2]-scores[1]})
        )
        .unwrap();
    }
}
struct Batch<'a> {
    lab: Lab<'a>,
    cases: &'a [Case],
    next: u64,
    out: File,
}
fn cases(dir: &Path) -> Vec<Case> {
    let cases: Vec<Case> = read_to_string(dir.join("index.jsonl"))
        .unwrap()
        .lines()
        .map(|v| serde_json::from_str(v).unwrap())
        .collect();
    assert_eq!(
        cases.len(),
        read_to_string(dir.join("index.complete"))
            .unwrap()
            .trim()
            .parse::<usize>()
            .unwrap()
    );
    cases
}
pub(super) fn fit(dir: &Path) {
    let cases = cases(dir);
    let initial = blank();
    let inputs: Vec<_> = initial
        .template
        .columns
        .keys()
        .filter(|r| !budget(r))
        .map(|r| Support::new(r, &cases))
        .collect();
    save(
        dir,
        "support.json",
        &inputs
            .iter()
            .map(|s| (&s.row, s.keys.len()))
            .collect::<BTreeMap<_, _>>(),
    );
    for s in &inputs {
        if s.keys.is_empty() {
            eprintln!(
                "no local observations for {}, retaining platform prices",
                s.row
            );
        }
    }
    assert!(
        inputs.iter().any(|s| !s.keys.is_empty()),
        "no training directions"
    );
    let rank = Rank::load(dir);
    let sources = training();
    let aux = census::extra();
    let lab = Lab {
        job: Job {
            rank: &rank,
            scope: Scope::Unrestricted,
        },
        sources,
        aux,
        clock: crate::joint::calibrated(),
    };
    let mut batch = Batch {
        lab,
        cases: &cases,
        next: 78111,
        out: File::create_new(dir.join("updates.jsonl")).expect("fresh fit"),
    };
    let mut direct = initial.clone();
    let mut fixed = initial;
    for (pass, mode) in [
        Mode::Static(0),
        Mode::Local(0),
        Mode::Local(1),
        Mode::Static(1),
    ]
    .into_iter()
    .enumerate()
    {
        let generation = match mode {
            Mode::Static(n) | Mode::Local(n) => n as u64,
        };
        let tasks = plans(&inputs, mode, 142 + generation);
        batch.next = 78111 + generation * 10000;
        let p = if matches!(mode, Mode::Static(_)) {
            &mut fixed
        } else {
            &mut direct
        };
        for (i, plan) in tasks.iter().enumerate() {
            eprintln!(
                "pass {pass} paired intervention {i}/{} {} {} gates {}",
                tasks.len(),
                plan.axes[0].row,
                plan.axes[1].row,
                p.gates.len()
            );
            writeln!(batch.out, "{}", json!({"pass":pass,"trial":i})).unwrap();
            plan.train(p, &mut batch);
        }
        save(dir, &format!("step-{pass}.json"), p);
    }
    save(dir, "rows-static.json", &fixed);
    save(dir, "rows.json", &direct);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn two_decisions_can_win_after_both_single_edits_lose() {
        assert_eq!(gains([40, 60, 55, 10]), [0, -20, -15, 30]);
        assert_eq!(gains([17; 4]), [0; 4]);
    }
    #[test]
    fn each_local_flip_is_an_involution() {
        let mut model = blank();
        for row in model.template.columns.keys().cloned().collect::<Vec<_>>() {
            for scope in Local::scopes(&row) {
                let d = Direction {
                    row: row.clone(),
                    scope: scope.to_string(),
                    complement: true,
                    key: Some(Key {
                        path: vec![0, 1],
                        token: 0x101,
                    }),
                };
                d.toggle(&mut model);
                assert_eq!(model.gates.len(), 1);
                let _ = model.model();
                d.toggle(&mut model);
                assert!(model.gates.is_empty());
            }
        }
    }
}

// A receipt from the scope does not establish that a row price changed.
// For every unexposed row, compare the key and its complement in exactly
// the same context. The fourth arm is the constant gate. Preserve the
// frozen checkpoint and write any follow-up proposal separately.
pub(super) fn contrast(dir: &Path) {
    let cases = cases(dir);
    let initial = load(dir, "rows.json");
    let mut pass = None;
    let mut eligible = BTreeSet::<String>::new();
    let mut changed = BTreeSet::<String>::new();
    for s in read_to_string(dir.join("updates.jsonl")).unwrap().lines() {
        let record: Value = serde_json::from_str(s).expect("update line");
        if let Some(n) = record["pass"].as_u64() {
            pass = Some(n);
        }
        if matches!(pass, Some(1 | 2)) && record.get("update").is_some() {
            let axes = record["axes"].as_array().unwrap();
            let seen = record["changed_weights"].as_array().unwrap();
            for (axis, n) in axes.iter().zip(seen).take(2) {
                let r = axis["row"].as_str().unwrap().to_owned();
                eligible.insert(r.clone());
                if n.as_u64().unwrap() > 0 {
                    changed.insert(r);
                }
            }
        }
    }
    assert_eq!(
        eligible.len(),
        initial
            .template
            .columns
            .keys()
            .filter(|r| !budget(r))
            .count(),
        "missing training receipt"
    );
    let rank = Rank::load(dir);
    let mut lab = Lab {
        job: Job {
            rank: &rank,
            scope: Scope::Unrestricted,
        },
        sources: training(),
        aux: census::extra(),
        clock: crate::joint::calibrated(),
    };
    let mut proposal = initial;
    let mut seed = 987012;
    let mut out = File::create_new(dir.join("contrast.jsonl")).expect("fresh contrast log");
    for row in eligible.difference(&changed) {
        let s = Support::new(row, &cases);
        let (d, _) = s.pick(Mode::Local(0));
        let mut bias = d.clone();
        bias.key = None;
        let mut alternatives = std::array::from_fn(|_| proposal.clone());
        d.toggle(&mut alternatives[1]);
        bias.toggle(&mut alternatives[2]);
        d.toggle(&mut alternatives[3]);
        bias.toggle(&mut alternatives[3]);
        let mut shifts = [0usize; 4];
        let mut gain = [0i64; 4];
        for c in cases.iter().filter(|c| c.visits.counts.contains_key(row)) {
            let result = lab.trial(c, &alternatives, seed);
            let delta = gains(result.cost);
            for (i, v) in result.seen.iter().enumerate() {
                shifts[i] += v.changed.get(row).copied().unwrap_or(0);
                gain[i] += delta[i];
            }
            writeln!(
                out,
                "{}",
                json!({"axis":d,"name":c.name,"seed":seed,"result":result})
            )
            .unwrap();
            seed += 1;
        }
        assert_eq!(shifts[0], 0, "previously active row");
        assert!(shifts[1] + shifts[3] > 0, "neither polarity reached {row}");
        let best = [0, 1, 3]
            .into_iter()
            .min_by_key(|&k| (Reverse(gain[k]), k))
            .unwrap();
        proposal = alternatives[best].clone();
        eprintln!("{row} applied events {shifts:?} gain {gain:?} conditional winner {best}");
        writeln!(
            out,
            "{}",
            json!({"axis":d,"applied":shifts,"gains":gain,"winner":best})
        )
        .unwrap();
    }
    save(dir, "contrast.json", &proposal);
}
