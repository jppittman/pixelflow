//! Fit one ordered graph predicate with two outputs. The controller only
//! proposes existing gates. Deployment, projection and pricing are unchanged.
use super::*;
use pixelflow_codegen::packed::projection::{Masks, Signed};
use pixelflow_search::contraction::rows::updates::Prices;
use std::io::{BufRead, BufReader};

pub(super) fn prepare(bank: &mut Batch<'_>, objective: &mut objective::Objective<'_>) -> bool {
    // Any address in the training vocabulary can win later. Only the full
    // live query stream, including missing operands, can certify a skip.
    for case in bank.cases {
        for (scope, keys) in &case.keys {
            for (key, _) in keys {
                objective.register(scope, &key.path);
            }
        }
    }
    if let Some(file) = std::env::var_os("PF_PAIR_EVIDENCE") {
        let count = import(
            bank,
            BufReader::new(File::open(file).expect("read static discovery log")),
        );
        assert!(count > 0, "no matching training squares");
        eprintln!("Transferred {count} discovery squares, dependencies only");
        true
    } else {
        false
    }
}

// A previous static fit can expose rows that the current gates mask. Import
// trace edges only, never its winners, timings or evaluations on other inputs.
fn import(bank: &mut Batch<'_>, log: impl BufRead) -> usize {
    let mut axes = None;
    let mut count = 0;
    for line in log.lines() {
        let mut row: Value =
            serde_json::from_str(&line.expect("read square")).expect("malformed discovery log");
        if row.get("step").is_some() {
            let pair: [Value; 2] =
                serde_json::from_value(row["axes"].take()).expect("expected static controls");
            axes = Some(pair.map(|axis| {
                let label = |v: &Value| v.as_str().expect("missing control name").to_owned();
                if let Some(p) = axis.get("Price") {
                    let name = label(&p["name"]);
                    let i = usize::try_from(p["index"].as_u64().expect("missing price index"))
                        .expect("price index overflow");
                    assert_eq!(
                        pixelflow_ir::PlatformCostVector::column_names().get(i),
                        Some(&name.as_str()),
                        "wrong discovery price"
                    );
                    (name, String::new())
                } else {
                    let d = &axis["Row"];
                    let name = label(&d["row"]);
                    let scope = label(&d["scope"]);
                    assert!(
                        !budget(&name) && Local::scopes(&name).contains(&scope.as_str()),
                        "invalid discovery row"
                    );
                    (name, scope)
                }
            }));
        } else if row["stage"] == "fit" {
            let i = bank
                .cases
                .iter()
                .position(|c| c.name == row["name"])
                .expect("discovery source outside corpus");
            let out: Outcome =
                serde_json::from_value(row["result"].take()).expect("incomplete discovery square");
            assert_eq!(out.charged.len(), 4);
            for program in &out.charged {
                assert_eq!(
                    program["key"],
                    json!(bank.lab.sources[i].key()),
                    "wrong source"
                );
                assert_eq!(program["cap_per_search"], json!(CAP), "wrong search budget");
                assert_eq!(
                    program["wall_ns"],
                    json!(WALL.as_nanos()),
                    "wrong compile limit"
                );
                assert_eq!(program["path"], "cpu-scene", "wrong discovery program");
            }
            let names = axes
                .as_ref()
                .expect("missing controls")
                .each_ref()
                .map(|(r, s)| (r.as_str(), s.as_str()));
            out.observe(
                &mut bank.deps,
                Intervention {
                    case: i,
                    axes: names,
                },
            );
            count += 1;
        } else {
            assert!(
                row["stage"] == "repeat"
                    || row["stage"] == "replay"
                    || ["update", "corpus_window", "proposed_compiles"]
                        .iter()
                        .any(|&k| row.get(k).is_some()),
                "unknown static record"
            );
        }
    }
    count
}

#[derive(Serialize)]
pub(super) struct Pair {
    rows: [String; 2],
    scope: String,
    sites: Vec<usize>,
    support: [usize; 5],
}

impl Batch<'_> {
    pub(super) fn rank_pairs(&self, rows: &[Support], limit: usize, rng: &mut Rng) -> Vec<Pair> {
        let cases = self.cases;
        let names: Vec<_> = rows
            .iter()
            .flat_map(|s| {
                let scopes: BTreeSet<_> = s.keys.iter().map(|k| k.scope.as_str()).collect();
                scopes.into_iter().map(|scope| (s.row.as_str(), scope))
            })
            .collect();
        let mut jobs = Vec::new();
        let mut remaining = limit;
        for (x, y, support) in self.deps.ranked(&names, cases.len()) {
            if remaining < 2 {
                break;
            }
            let (a, b) = (names[x], names[y]);
            // Distinct decision scopes share one earlier DAG query at the frame
            // boundary. Local gates can still override that prior downstream.
            let scope = if a.1 == b.1 { a.1 } else { "frame" };
            let mut sites: Vec<_> = (0..cases.len())
                .filter(|&i| {
                    let c = &cases[i];
                    c.keys.contains_key(scope)
                        && [a, b].iter().any(|d| c.visits.counts.contains_key(d.0))
                })
                .collect();
            rng.shuffle(&mut sites);
            sites.sort_by_key(|&i| Reverse(self.deps.signal(a, b, i)));
            // The leading hypothesis can use all available training inputs.
            // Every batch of five consumes a slot, plus one for validation.
            sites.truncate(CONTEXTS * if jobs.is_empty() { remaining - 1 } else { 1 });
            if sites.len() < 2 {
                eprintln!("No contrast across inputs for {a:?} and {b:?}");
                continue;
            }
            remaining -= sites.len().div_ceil(CONTEXTS) + 1;
            jobs.push(Pair {
                rows: [a.0.into(), b.0.into()],
                scope: scope.into(),
                sites,
                support,
            });
        }
        jobs.reverse();
        jobs
    }
}

// Ascend the measured joint surplus by adding or removing one ordered
// term at a time. XOR inside each query, THEN test whether a case has
// a live query on each output. XOR of per-case unions is unsound here.
// The support test is a proposal heuristic. The true four corners and
// complete downstream timings decide whether to install the proposal.
type Split = (Vec<Key>, bool, i64, Vec<bool>);
fn predicate(reads: &SeenInputs, sites: &[usize], gain: &[i64]) -> Option<Split> {
    assert_eq!(gain.len(), sites.len());
    let keys = reads
        .values()
        .flatten()
        .flatten()
        .flatten()
        .collect::<BTreeSet<_>>();
    let mut terms = Vec::<Key>::new();
    let mut bias = false;
    let mut best = 0;
    let mut result = None;
    loop {
        let queries = sites
            .iter()
            .map(|i| {
                reads.get(i).map(|pair| {
                    pair.each_ref().map(|inputs| {
                        inputs
                            .iter()
                            .map(|q| (q, terms.iter().fold(bias, |acc, t| acc ^ q.contains(t))))
                            .collect::<Vec<_>>()
                    })
                })
            })
            .collect::<Vec<_>>();
        let mut candidates = Vec::new();
        for &k in &keys {
            if terms.len() == 1 && terms.contains(k) {
                continue;
            }
            for complement in [false, true] {
                let mask: Vec<_> = queries
                    .iter()
                    .map(|pair| {
                        pair.as_ref().is_some_and(|pair| {
                            pair.iter().all(|row| {
                                row.iter().any(|(q, on)| *on ^ q.contains(k) ^ complement)
                            })
                        })
                    })
                    .collect();
                if mask.contains(&true) && mask.contains(&false) {
                    candidates.push((k, complement, mask));
                }
            }
        }
        if candidates.is_empty() {
            break;
        }
        let masks = Masks::new(candidates.len(), sites.len(), |r, c| candidates[r].2[c]);
        let mut scores = Signed::new(1, &masks, Prices::default());
        let _schedule = scores.replace(gain);
        let (i, &score) = scores
            .row(0)
            .iter()
            .enumerate()
            .max_by_key(|(i, v)| (**v, Reverse(candidates[*i].0.path.len()), Reverse(*i)))
            .expect("empty support projection");
        if score <= best {
            break;
        }
        let (key, flip, mask) = &candidates[i];
        if let Some(pos) = terms.iter().position(|t| t == *key) {
            terms.remove(pos);
        } else {
            terms.push((*key).clone());
        }
        bias ^= *flip;
        best = score;
        result = Some((terms.clone(), bias, best, mask.clone()));
    }
    result
}

pub(super) struct Update<'a> {
    pub(super) policy: &'a mut Joint,
    pub(super) pass: usize,
    pub(super) step: usize,
}

enum Trigger<'a> {
    Always,
    When { keys: &'a [Key], complement: bool },
}

impl Pair {
    fn square(&self, policy: &Joint, trigger: Trigger<'_>) -> [Joint; 4] {
        std::array::from_fn(|k| {
            let mut q = policy.clone();
            for (i, name) in self.rows.iter().enumerate() {
                if k & (1 << i) != 0 {
                    let mut toggle = |key: Option<Key>, complement| {
                        Direction {
                            row: name.clone(),
                            scope: self.scope.clone(),
                            key,
                            complement,
                        }
                        .toggle(&mut q.local)
                    };
                    match trigger {
                        Trigger::Always => toggle(None, false),
                        Trigger::When { keys, complement } => {
                            assert!(!keys.is_empty(), "empty learned predicate");
                            for (pos, key) in keys.iter().enumerate() {
                                toggle(Some(key.clone()), pos == 0 && complement);
                            }
                        }
                    }
                }
            }
            q
        })
    }

    pub(super) fn run(
        &self,
        bank: &mut Batch<'_>,
        objective: &mut objective::Objective<'_>,
        update: Update<'_>,
    ) -> usize {
        let Update { policy, pass, step } = update;
        let names = self
            .rows
            .each_ref()
            .map(|r| (r.as_str(), self.scope.as_str()));
        let fit = Fit::Conditional(Axes::Both);
        let inputs = &self.sites;
        writeln!(
            bank.out,
            "{}",
            json!({"step":step,"pass":pass,"calibration":self})
        )
        .expect("record calibration");
        let cost = inputs.len().div_ceil(CONTEXTS);
        let reads = Reads::default();
        let probes = self.square(policy, Trigger::Always);
        let (_, times) = Window {
            policies: &probes,
            inputs,
            fit,
        }
        .compare(
            bank,
            price::Stage::Calibrate {
                axes: names,
                reads: &reads,
            },
        );
        assert_eq!(inputs.len(), times.len(), "incomplete calibration clocks");
        // How much does the pair buy over the best simpler alternative?
        let mut clocks = vec![[1, 1]; bank.cases.len()];
        for (&i, t) in inputs.iter().zip(&times) {
            clocks[i] = [t[0].min(t[1]).min(t[2]), t[3]];
        }
        let all = objective.differences(&clocks);
        let gain = inputs.iter().map(|&i| all[i]).collect::<Vec<_>>();
        let evidence = reads.0.lock().expect("pair calibration");
        let gate = predicate(&evidence, inputs, &gain);
        writeln!(
            bank.out,
            "{}",
            json!({"pair_gain_q16":gain,"gate":gate,"read_support":evidence.len(),"slots":cost})
        )
        .expect("record projection");
        let Some((keys, complement, score, mask)) = gate else {
            eprintln!("pass {pass} step {step} {:?} no positive split", self.rows);
            return cost;
        };
        let mut selected: Vec<_> = (0..inputs.len()).filter(|&j| mask[j]).collect();
        selected.sort_by_key(|&j| Reverse(gain[j]));
        let chosen: Vec<_> = selected
            .into_iter()
            .take(CONTEXTS)
            .map(|j| inputs[j])
            .collect();
        let inputs = &chosen;
        let proposals = self.square(
            policy,
            Trigger::When {
                keys: &keys,
                complement,
            },
        );
        writeln!(bank.out,"{}",json!({"step":step+cost,"sites":inputs,"pass":pass,"pair":self,"keys":keys,"complement":complement,"projected_q16":score})).expect("record learned predicate");
        let winner = Window {
            policies: &proposals,
            inputs,
            fit,
        }
        .choose(bank, objective, names);
        eprintln!(
            "pass {pass} step {} {:?} conditional corner {winner}",
            step + cost,
            self.rows
        );
        *policy = proposals[winner].clone();
        cost + 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measured_joint_response_selects_polarity() {
        let mut reads = SeenInputs::new();
        for i in 0..4 {
            let input = if i < 2 {
                vec![Key {
                    path: vec![1, 0],
                    token: 42,
                }]
            } else {
                vec![]
            };
            for row in reads.entry(i).or_default() {
                row.insert(input.clone());
            }
        }
        let select = |g: &[i64]| predicate(&reads, &[0, 1, 2, 3], g);
        let (key, flip, score, _) = select(&[10, 2, -8, -7]).unwrap();
        assert_eq!(key[0].path, [1, 0]);
        assert!(!flip);
        assert_eq!(score, 12);
        assert!(select(&[-10, -2, 8, 7]).unwrap().1);
        assert!(select(&[-2, -3, 0, 0]).is_none());
    }

    #[test]
    fn parity_is_local_to_the_consumed_query() {
        let mut reads = SeenInputs::new();
        let keys = [0, 1].map(|i| Key {
            path: vec![i],
            token: 42,
        });
        for i in 0..4 {
            let q = keys
                .iter()
                .enumerate()
                .filter(|(bit, _)| i & (1 << bit) != 0)
                .map(|(_, v)| v.clone())
                .collect::<Vec<_>>();
            for row in reads.entry(i).or_default() {
                row.insert(q.clone());
            }
        }
        // Two separate readers, each with exactly one of the terms.
        for row in reads.entry(4).or_default() {
            for k in &keys {
                row.insert(vec![k.clone()]);
            }
        }
        let (terms, bias, score, mask) =
            predicate(&reads, &[0, 1, 2, 3, 4], &[-7, 12, 10, -4, 3]).unwrap();
        assert_eq!(terms, keys);
        assert!(!bias);
        assert_eq!(score, 25);
        assert_eq!(mask, [false, true, true, false, true]);
    }

    #[test]
    fn same_ordered_predicate_changes_both_rows_and_roundtrips() {
        let p = Joint::new(blank());
        let pair = Pair {
            rows: [
                "costs.extraction.keep_tree".into(),
                "costs.extraction.choice".into(),
            ],
            scope: "extract".into(),
            sites: vec![],
            support: [0; 5],
        };
        let key = Key {
            path: vec![1, 0],
            token: 42,
        };
        let keys = vec![key.clone()];
        for complement in [false, true] {
            let policies = pair.square(
                &p,
                Trigger::When {
                    keys: &keys,
                    complement,
                },
            );
            for (i, policy) in policies.iter().enumerate() {
                let bytes = serde_json::to_vec(policy).unwrap();
                let saved: Joint = serde_json::from_slice(&bytes).unwrap();
                let model = saved.model();
                for path in [vec![1, 0], vec![0, 1]] {
                    let actual = model.focus_edits("extract", &|p| (p == path).then_some(42));
                    for (bit, name) in pair.rows.iter().enumerate() {
                        assert_eq!(
                            actual.iter().any(|((r, _), _)| *r == name.as_str()),
                            i & (1 << bit) != 0 && ((path == key.path) ^ complement)
                        );
                    }
                }
            }
            let back = pair.square(
                &policies[3],
                Trigger::When {
                    keys: &keys,
                    complement,
                },
            );
            assert!(back[3].local.gates.is_empty());
        }
    }
}
