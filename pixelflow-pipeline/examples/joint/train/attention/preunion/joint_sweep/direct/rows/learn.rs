//! Fit two directions together, including the response of all later
//! decisions to each local edit. The rest of the current policy stays fixed.
use super::*;
use crate::joint::factorial::{Table, classes};
use census::Case;
pub(in crate::joint::train::attention) mod objective;
pub(super) mod platform;
pub(super) mod price;
pub(super) mod priced;

#[derive(Serialize, Clone)]
struct Direction {
    row: String,
    scope: String,
    key: Option<Key>,
    complement: bool,
}
impl Direction {
    fn control(&self) -> Control<'_> {
        (&self.row, &self.scope)
    }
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
struct Coordinate {
    scope: String,
    key: Key,
    present: BTreeSet<usize>,
    absent: BTreeSet<usize>,
}

struct Support {
    row: String,
    // A case can contain both polarities at different decision sites.
    // Use sampled scope probes only, with no timings or held-out inputs.
    keys: Vec<Coordinate>,
}
impl Support {
    fn new(row: &str, cases: &[Case]) -> Self {
        let mut counts = BTreeMap::<(String, Key), BTreeMap<usize, usize>>::new();
        for (i, c) in cases.iter().enumerate() {
            if !c.visits.counts.contains_key(row) {
                continue;
            }
            for &scope in Local::scopes(row) {
                if let Some(keys) = c.keys.get(scope) {
                    for (k, n) in keys {
                        assert!(
                            *n > 0 && *n <= census::samples(c.calls[scope]),
                            "invalid sample count"
                        );
                        let column = counts.entry((scope.into(), k.clone())).or_default();
                        assert!(column.insert(i, *n).is_none(), "duplicate scope probe");
                    }
                }
            }
        }
        let mut keys: Vec<_> = counts
            .into_iter()
            .map(|((scope, key), hits)| {
                let absent = cases
                    .iter()
                    .enumerate()
                    .filter_map(|(i, case)| {
                        let total = census::samples(*case.calls.get(&scope)?);
                        (case.visits.counts.contains_key(row)
                            && hits.get(&i).copied().unwrap_or(0) < total)
                            .then_some(i)
                    })
                    .collect();
                Coordinate {
                    scope,
                    key,
                    present: hits.into_keys().collect(),
                    absent,
                }
            })
            .collect();
        let touched = cases
            .iter()
            .filter(|c| c.visits.counts.contains_key(row))
            .count();
        keys.sort_by_key(|c| {
            (
                Reverse(c.present.len() * (touched - c.present.len() + 1)),
                c.key.path.len(),
            )
        });
        Self {
            row: row.to_owned(),
            keys,
        }
    }
    fn pick(&self, mode: Mode) -> Option<(Direction, BTreeSet<usize>)> {
        let n = match mode {
            Mode::Static(pass) | Mode::Local(pass) => pass,
        };
        // Match the static intervention to the exact contexts in which its
        // conditional counterpart can fire, including complemented probes.
        let flipped = n == 1;
        let coord = self
            .keys
            .iter()
            .cycle()
            .skip(n)
            .take(self.keys.len())
            .find(|k| !flipped || !k.absent.is_empty())?;
        let conditional = matches!(mode, Mode::Local(_));
        Some((
            Direction {
                row: self.row.clone(),
                scope: coord.scope.clone(),
                key: conditional.then(|| coord.key.clone()),
                complement: conditional && flipped,
            },
            if flipped {
                coord.absent.clone()
            } else {
                coord.present.clone()
            },
        ))
    }
}

struct Plan {
    axes: [Direction; 2],
    inputs: Vec<usize>,
}
struct Guidance<'a> {
    deps: &'a Dependencies,
    cases: usize,
}
impl Guidance<'_> {
    // Freeze support and pair order before either matched arm updates evidence.
    fn matched(&self, inputs: &[Support], generation: usize) -> [(Mode, Vec<Plan>); 2] {
        let mut modes = [Mode::Static(generation), Mode::Local(generation)];
        if generation == 1 {
            modes.reverse();
        }
        let tasks = modes.map(|mode| (mode, self.plans(inputs, mode)));
        let [(_, first), (_, second)] = &tasks;
        assert_eq!(
            first.len(),
            second.len(),
            "different budgets across matched policies"
        );
        for (a, b) in first.iter().zip(second) {
            assert_eq!(a.inputs, b.inputs, "case mismatch across matched policies");
            assert_eq!(
                a.axes.each_ref().map(Direction::control),
                b.axes.each_ref().map(Direction::control),
                "different axes across matched policies"
            );
        }
        tasks
    }
    fn plans(&self, inputs: &[Support], mode: Mode) -> Vec<Plan> {
        const SITES: usize = 5;
        let generation = match mode {
            Mode::Static(g) | Mode::Local(g) => g,
        };
        let deps = self.deps;
        let cases = self.cases;
        let mut rng = Rng(142 + generation as u64);
        let mut jobs = vec![];
        let mut todo: Vec<_> = inputs
            .iter()
            .filter(|k| !k.keys.is_empty())
            .filter_map(|k| {
                let pair = k.pick(mode);
                if pair.is_none() {
                    eprintln!("no sampled complemented probe for {}", k.row);
                }
                pair
            })
            .collect();
        rng.shuffle(&mut todo);
        todo.sort_by_key(|(_, set)| Reverse(set.len()));
        let names: Vec<_> = todo.iter().map(|d| d.0.control()).collect();
        let ranked = deps.ranked(&names, cases);
        let mut pairs = Vec::new();
        let mut taken = BTreeSet::new();
        for (i, j, _) in ranked {
            if pairs.len() >= todo.len() / 4 {
                break;
            }
            if taken.contains(&i) || taken.contains(&j) {
                continue;
            }
            let ((x, a), (y, b)) = (&todo[i], &todo[j]);
            if a.union(b)
                .any(|&k| deps.signal(x.control(), y.control(), k).is_some())
            {
                taken.extend([i, j]);
                pairs.push((todo[i].clone(), todo[j].clone()));
            }
        }
        todo = todo
            .into_iter()
            .enumerate()
            .filter_map(|(i, p)| (!taken.contains(&i)).then_some(p))
            .collect();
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
                    .filter_map(|s| s.pick(mode))
                    .max_by_key(|(_, b)| a.intersection(b).count())
                    .expect("no second row")
            } else {
                todo.remove(partners[rng.next() as usize % partners.len()])
            };
            pairs.push(((x, a), (y, b)));
        }
        for ((x, a), (y, b)) in pairs {
            let mut common: Vec<_> = a.intersection(&b).copied().collect();
            rng.shuffle(&mut common);
            let mut rest: Vec<_> = a.symmetric_difference(&b).copied().collect();
            rng.shuffle(&mut rest);
            // Even disjoint directions need one observed case each. They cannot
            // demonstrate an interaction without both firing in one continuation.
            if common.is_empty() {
                let matches = |i: &usize| a.contains(i) != a.contains(&rest[0]);
                let other = rest
                    .iter()
                    .position(matches)
                    .expect("empty contrast direction");
                rest.swap(1, other);
            }
            let mut chosen = common;
            chosen.extend(rest);
            // Reserve one shared case even if five higher-priority signals
            // touch only one axis. Disjoint probes already have one case each.
            if !a.is_disjoint(&b) {
                chosen.sort_by_key(|&i| Reverse(deps.signal(x.control(), y.control(), i)));
                let shared = chosen
                    .iter()
                    .position(|i| a.contains(i) && b.contains(i))
                    .expect("missing common support");
                if shared >= SITES {
                    chosen.swap(SITES - 1, shared);
                }
            }
            chosen.truncate(SITES);
            assert!(!chosen.is_empty());
            jobs.push(Plan {
                axes: [x, y],
                inputs: chosen,
            });
        }
        jobs
    }
}

// During a coverage replay, retain the ordered inputs of the two consumers.
// A query at an unrelated member of the same scope is not a training example.
type SeenInputs = BTreeMap<usize, [BTreeSet<Vec<Key>>; 2]>;
#[derive(Default)]
struct Reads(Arc<Mutex<SeenInputs>>);
impl Reads {
    fn observe(&self, model: &SearchModel, case: &Case, names: [Control; 2]) -> SearchModel {
        let [(a, scope), (b, other)] = names;
        assert_eq!(scope, other);
        let scope = scope.to_owned();
        let rows = [a.to_owned(), b.to_owned()];
        let i = case.index;
        let sink = Arc::clone(&self.0);
        let paths = case.keys[&scope]
            .iter()
            .map(|(k, _)| k.path.clone())
            .collect::<BTreeSet<_>>();
        let project = move |probe: &Probe<'_>| {
            paths
                .iter()
                .filter_map(|path| {
                    probe(path).map(|token| Key {
                        path: path.clone(),
                        token,
                    })
                })
                .collect::<Vec<_>>()
        };
        if scope == "frame" {
            // One inherited prior applies to both stages of this frame.
            return model.clone().observe_focus(move |s, q| {
                if s == "frame" {
                    let keys = project(q);
                    let mut data = sink.lock().expect("frame read receipt");
                    for set in data.entry(i).or_default() {
                        set.insert(keys.clone());
                    }
                }
            });
        }
        let rows = Arc::new(rows);
        model.clone().observe_local_reads(move |s, q| {
            if s != scope {
                return None;
            }
            let keys = project(q);
            let sink = Arc::clone(&sink);
            let rows = Arc::clone(&rows);
            Some(Arc::new(move |name| {
                if let Some(j) = rows.iter().position(|r| r == name) {
                    sink.lock()
                        .expect("coefficient receipt")
                        .entry(i)
                        .or_default()[j]
                        .insert(keys.clone());
                }
            }))
        })
    }
}

struct Lab<'a> {
    job: Job<'a>,
    sources: Vec<Source>,
    aux: Option<Corpus>,
}
const ROUNDS: usize = 24;
#[derive(Serialize, Deserialize)]
struct Outcome {
    ids: [usize; 4],
    charged: Vec<Value>,
    seen: [census::Visit; 4],
    clocks: [Vec<i128>; 4],
    changes: [usize; 4],
    cost: [i64; 4],
}
fn medians(ids: [usize; 4], clocks: &[Vec<i128>; 4]) -> [i128; 4] {
    if ids == [0; 4] {
        return [1; 4];
    }
    ids.map(|id| {
        let mut a: Vec<_> = (0..4)
            .filter(|&k| ids[k] == id)
            .flat_map(|k| clocks[k].iter().copied())
            .collect();
        assert!(
            a.len() >= ROUNDS && a.len().is_multiple_of(ROUNDS),
            "incomplete clocks"
        );
        a.sort_unstable();
        a[a.len() / 2]
            .checked_add(a[a.len() / 2 - 1])
            .expect("median overflow")
    })
}

struct Intervention<'a> {
    case: usize,
    axes: [Control<'a>; 2],
}

impl Outcome {
    fn observe(&self, deps: &mut Dependencies, intervention: Intervention<'_>) {
        let Intervention { case, axes } = intervention;
        for (bit, source) in [(1, axes[0]), (2, axes[1])] {
            for i in [0, 3 ^ bit] {
                let j = i ^ bit;
                let (a, b) = (&self.seen[i], &self.seen[j]);
                deps.record(
                    Contrast {
                        source,
                        case,
                        identical: self.ids[i] == self.ids[j],
                        counts: [&a.counts, &b.counts],
                    },
                    |r| a.changed.contains_key(r) || b.changed.contains_key(r),
                );
            }
        }
    }
}
struct Measurement<'a> {
    seed: u64,
    seen: [Arc<Mutex<census::Visit>>; 4],
    capture: Option<(&'a Reads, [Control<'a>; 2])>,
}
impl Lab<'_> {
    fn trial(&mut self, case: &Case, policy: &[Local; 4], seed: u64) -> Outcome {
        let seen: [_; 4] = std::array::from_fn(|_| Arc::new(Mutex::new(census::Visit::default())));
        let i = case.index;
        let extra = self.aux.as_ref();
        let models: [_; 4] = std::array::from_fn(|k| {
            if !case.auxiliary {
                return policy[k].model();
            }
            let prior = extra.as_ref().expect("mixed inventory missing").prior(i);
            let model = census::at(policy[k].clone(), prior).model();
            census::observe(model, seen[k].clone())
        });
        self.measure(
            case,
            &models,
            Measurement {
                seen,
                seed,
                capture: None,
            },
        )
    }

    fn measure(
        &mut self,
        case: &Case,
        models: &[SearchModel; 4],
        measurement: Measurement<'_>,
    ) -> Outcome {
        let Measurement {
            seed,
            seen,
            capture,
        } = measurement;
        assert!(
            capture.is_none() || !case.auxiliary,
            "pair calibration requires a CPU scene"
        );
        let i = case.index;
        let mut extra = self.aux.as_mut();
        let mut charged = vec![];
        let mut table = if case.auxiliary {
            let aux = extra.as_mut().expect("mixed inventory missing");
            let (s, j) = aux.locate(i);
            assert_eq!(case.name, aux.name(i));
            aux.0[s].four(j, models.each_ref(), seed, ROUNDS)
        } else {
            let src = &self.sources[i];
            assert_eq!(src.name, case.name);
            let mut corners = models.each_ref().map(|m| self.job.compile(src, m));
            let ids = classes(&corners, Program::same);
            charged = corners.iter().map(|c| c.log.clone()).collect();
            let changed = std::array::from_fn(|i| corners[0].changed(&corners[i]));
            let measured = if ids == [0; 4] {
                Table::cancelled(ids, changed)
            } else {
                Table::measure(ids, changed, seed, ROUNDS, |k| corners[k].sample())
            };
            // Finish all four clocks before a coverage replay can warm caches
            // or change the relative order of the timed compilations.
            for k in 0..4 {
                let traced = capture
                    .filter(|_| k == 3)
                    .map(|(reads, names)| reads.observe(&models[k], case, names));
                self.job.verify_coverage(
                    src,
                    traced.as_ref().unwrap_or(&models[k]),
                    &corners[k],
                    seen[k].clone(),
                );
            }
            measured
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
            let pair = extra.expect("mixed inventory missing").pair(
                i,
                [&models[0], &models[k]],
                seed,
                ROUNDS,
            );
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
            regret(medians(ids, &clocks))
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

fn regret(t: [i128; 4]) -> [i64; 4] {
    let best = *t.iter().min().unwrap();
    assert!(best > 0);
    t.map(|v| {
        i64::try_from((v - best).checked_mul(1_000_000).expect("regret overflow") / best)
            .expect("regret overflow")
    })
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
            result.observe(
                &mut bank.deps,
                Intervention {
                    case: i,
                    axes: self.axes.each_ref().map(Direction::control),
                },
            );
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
    deps: Dependencies,
    lab: Lab<'a>,
    cases: &'a [Case],
    next: u64,
    out: File,
}
fn cases(dir: &Path) -> Vec<Case> {
    cases_at(dir, census::RANKED)
}
fn cases_at(dir: &Path, scene: &str) -> Vec<Case> {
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
    for case in &cases {
        assert_eq!(
            case.compiler_path,
            if case.auxiliary { "auxiliary" } else { scene },
            "wrong census path for {}",
            case.name
        );
    }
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
    let aux = cases.iter().any(|c| c.auxiliary).then(census::extra);
    let lab = Lab {
        job: Job { rank: Some(&rank) },
        sources,
        aux,
    };
    let mut batch = Batch {
        deps: Default::default(),
        lab,
        cases: &cases,
        next: 78111,
        out: File::create_new(dir.join("updates.jsonl")).expect("fresh fit"),
    };
    let mut direct = initial.clone();
    let mut fixed = initial;
    for generation in 0..2 {
        let scheduled = Guidance {
            deps: &batch.deps,
            cases: cases.len(),
        }
        .matched(&inputs, generation);
        for (side, (mode, tasks)) in scheduled.into_iter().enumerate() {
            let pass = generation * 2 + side;
            batch.next = 78111 + generation as u64 * 10000;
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
    }
    save(dir, "rows-static.json", &fixed);
    save(dir, "rows.json", &direct);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_cpu_corners_keep_four_compile_charges_and_four_coverage_replays() {
        let case = Case {
            name: "test/product".into(),
            index: 0,
            auxiliary: false,
            compiler_path: "cpu-scene".into(),
            visits: census::Visit::default(),
            calls: BTreeMap::new(),
            keys: BTreeMap::new(),
        };
        let field = Kernel::x().mul(&Kernel::y()).sin();
        let mut lab = Lab {
            job: Job { rank: None },
            sources: vec![Source::kernel(case.name.clone(), field)],
            aux: None,
        };
        let mut gate = blank();
        gate.gates.push(Gate {
            row: "costs.extraction.member".into(),
            scope: "extract".into(),
            bias: true,
            keys: Vec::new(),
        });
        let result = lab.trial(&case, &std::array::from_fn(|_| gate.clone()), 0);
        assert_eq!(result.ids, [0; 4]);
        assert_eq!(result.charged.len(), 4);
        assert!(result.clocks.iter().all(Vec::is_empty));
        for visit in result.seen {
            assert!(visit.counts["costs.extraction.allowance"] > 0);
            assert!(visit.changed["costs.extraction.member"] > 0);
        }
    }

    #[test]
    fn complement_uses_misses_including_missing_ports_and_mixed_cases() {
        let row = "allocation.evict";
        let key = Key {
            path: vec![1],
            token: 31,
        };
        let case = |n| Case {
            index: 0,
            name: "toy".into(),
            auxiliary: false,
            compiler_path: "cpu-scene".into(),
            visits: census::Visit {
                counts: [(row.to_owned(), 1)].into(),
                ..Default::default()
            },
            calls: [("eviction".into(), 33)].into(),
            keys: [(
                "eviction".into(),
                if n == 0 {
                    vec![]
                } else {
                    vec![(key.clone(), n)]
                },
            )]
            .into(),
        };
        let support = Support::new(row, &[case(0), case(16), case(17)]);
        assert_eq!(support.pick(Mode::Local(0)).unwrap().1, [1, 2].into());
        for mode in [Mode::Static(1), Mode::Local(1)] {
            assert_eq!(support.pick(mode).unwrap().1, [0, 1].into());
        }
        assert!(
            Support::new(row, &[case(17)])
                .pick(Mode::Local(1))
                .is_none()
        );
    }
    #[test]
    fn matched_arms_keep_the_same_cases_and_discovered_pair() {
        let inputs = ["a", "b", "c", "d"].map(|row| Support {
            row: row.into(),
            keys: vec![Coordinate {
                scope: "scope".into(),
                key: Key {
                    path: vec![1],
                    token: 31,
                },
                present: [0, 1].into(),
                absent: (0..8).collect(),
            }],
        });
        let mut deps = Dependencies::default();
        let empty = BTreeMap::new();
        let visited = [("c", 1)].into();
        deps.record(
            Contrast {
                source: ("a", "scope"),
                case: 7,
                identical: true,
                counts: [&empty, &visited],
            },
            |_| true,
        );
        let [(_, local), (_, fixed)] = Guidance {
            deps: &deps,
            cases: 8,
        }
        .matched(&inputs, 1);
        assert_eq!(local[0].inputs[0], 7);
        assert_eq!(local[0].inputs, fixed[0].inputs);
        assert!(
            local[0]
                .axes
                .iter()
                .all(|d| d.key.is_some() && d.complement)
        );
        assert!(
            fixed[0]
                .axes
                .iter()
                .all(|d| d.key.is_none() && !d.complement)
        );
        let mut pair = local[0].axes.each_ref().map(|d| d.row.as_str());
        pair.sort();
        assert_eq!(pair, ["a", "c"]);
    }

    #[test]
    fn one_sided_signals_cannot_crowd_out_shared_support() {
        let inputs = ["a", "b"].map(|row| Support {
            row: row.into(),
            keys: vec![Coordinate {
                scope: "scope".into(),
                key: Key {
                    path: vec![1],
                    token: 31,
                },
                present: if row == "a" {
                    (0..6).collect()
                } else {
                    [5].into()
                },
                absent: BTreeSet::new(),
            }],
        });
        let mut deps = Dependencies::default();
        let empty = BTreeMap::new();
        let visited = [("b", 1)].into();
        for case in 0..5 {
            deps.record(
                Contrast {
                    source: ("a", "scope"),
                    case,
                    identical: true,
                    counts: [&empty, &visited],
                },
                |_| true,
            );
        }
        let [(_, fixed), (_, local)] = Guidance {
            deps: &deps,
            cases: 6,
        }
        .matched(&inputs, 0);
        for plans in [fixed, local] {
            assert_eq!(plans[0].inputs.len(), 5);
            assert!(plans[0].inputs.contains(&5));
        }
    }

    #[test]
    fn observe_keeps_the_other_axis_fixed() {
        let mut result = Outcome {
            ids: [0; 4],
            charged: Vec::new(),
            seen: Default::default(),
            clocks: Default::default(),
            changes: [0; 4],
            cost: [0; 4],
        };
        for i in [1, 3] {
            result.seen[i].counts.insert("active".to_string(), 1);
        }
        // The first edge only exists after the second intervention.
        result.seen[3].counts.insert("joint".to_string(), 1);
        let mut deps = Dependencies::default();
        let axes = [("a", "x"), ("b", "y")];
        result.observe(&mut deps, Intervention { case: 0, axes });
        assert!(deps.signal(axes[0], ("active", ""), 0).is_some());
        assert!(deps.signal(axes[1], ("active", ""), 0).is_none());
        assert!(deps.signal(axes[0], ("joint", ""), 0).is_some());
        assert!(deps.signal(axes[1], ("joint", ""), 0).is_some());
    }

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
                drop(model.model());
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
    // A CPU-only census can leave entire rows unexercised. Every supported
    // row must still have a receipt, even if its gate never changed a price.
    let supported: BTreeSet<_> = initial
        .template
        .columns
        .keys()
        .filter(|r| !budget(r) && !Support::new(r, &cases).keys.is_empty())
        .cloned()
        .collect();
    assert_eq!(
        eligible, supported,
        "training receipts disagree with census"
    );
    let rank = Rank::load(dir);
    let mut lab = Lab {
        job: Job { rank: Some(&rank) },
        sources: training(),
        aux: cases.iter().any(|c| c.auxiliary).then(census::extra),
    };
    let mut proposal = initial;
    let mut seed = 987012;
    let mut out = File::create_new(dir.join("contrast.jsonl")).expect("fresh contrast log");
    for row in eligible.difference(&changed) {
        let s = Support::new(row, &cases);
        let (d, _) = s.pick(Mode::Local(0)).expect("missing original probe");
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
