//! Binary policy per matrix row. Condition on all other sampled rows and
//! integrate this row exactly. The pullback of (1-p)L0+pL1 is L1-L0.
//! Every descendant runs again, including allocation. Shared row weights
//! stay shared across all occurrences, so each rollout contributes once.
use super::factorial::schema;
use super::{Corpus, Pair, Suites};
use pixelflow_codegen::platform_search_model;
use pixelflow_search::egraph::decision::{Coefficients, DecisionSchema, SearchModel, Site, budget};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, create_dir};
use std::io::Write;
use std::path::Path;
use std::sync::{Arc, Mutex};

pub(crate) mod attention;
mod dependency;
pub use attention::{learn, preunion};
use dependency::{Contrast, Control, Dependencies};
mod replay;
mod second;
pub use replay::resume;

type Row = &'static str;
type Seen = BTreeMap<Row, usize>;
const COIN: u64 = 8;
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn shuffle<T>(&mut self, list: &mut [T]) {
        for n in (2..=list.len()).rev() {
            list.swap(n - 1, self.next() as usize % n);
        }
    }
}

fn write_table(path: &Path, weights: &Coefficients) {
    let mut f = File::create_new(path).expect("cannot create checkpoint");
    writeln!(f, "matrix_row\tcolumn\tweight").unwrap();
    for (&(row, col), v) in weights {
        writeln!(f, "{row}\t{col}\t{v}").unwrap();
    }
    f.sync_all().unwrap();
}

#[cfg(test)]
fn install(table: &Coefficients) -> SearchModel {
    install_on(platform_search_model(), table)
}

fn install_on(prior: &SearchModel, table: &Coefficients) -> SearchModel {
    let model = prior
        .reweighted(table.iter().map(|(&k, &v)| (k, v)))
        .expect("invalid joint weights");
    assert_eq!(
        schema(table).project(model.coefficients()),
        *table,
        "partial installation"
    );
    model
}

// A bounded row direction, without a hand-selected list of performance
// features. Tier allowances can shrink. Never introduce an unbounded slope
// on a class count merely because a previously unused column exists.
fn proposal(stock: &Coefficients, rows: &[Row], rng: &mut Rng) -> Coefficients {
    let mut candidate = stock.clone();
    for &row in rows {
        let keys: Vec<_> = stock.keys().copied().filter(|k| k.0 == row).collect();
        let allowance = budget(row) || row == "exploration.rebuild";
        if allowance {
            for &key in &keys {
                let v = stock[&key];
                // Effort is the debit per unit of work. Halving unit debits
                // would make every optional extraction edit free.
                let w = if row == Site::ExtractionWork.row() {
                    v.checked_mul(2).expect("extraction effort price overflow")
                } else if row.ends_with(".floor") && v == 1 {
                    2
                } else if row.ends_with(".loss") && row != "exploration.blitz.loss" {
                    if v == 0 {
                        0
                    } else {
                        v.checked_mul(2).expect("tier price overflow")
                    }
                } else if v == 1 && row == "exploration.applications" {
                    2
                } else {
                    v / 2
                };
                candidate.insert(key, w);
            }
        } else {
            let scale = keys.iter().map(|k| stock[k]).max().unwrap().max(1);
            let mut cols = keys.clone();
            rng.shuffle(&mut cols);
            // Change a uniformly sampled subset, keeping all prices integral.
            for &k in cols.iter().take(1 + rng.next() as usize % cols.len()) {
                let v = stock[&k];
                let w = if v > 0 && rng.next() & 1 == 0 {
                    v / 2
                } else {
                    v.checked_add(scale.checked_mul(1 + (rng.next() % 4) as u32).unwrap())
                        .unwrap()
                };
                candidate.insert(k, w);
            }
        }
        if keys.iter().all(|k| candidate[k] == stock[k]) {
            let k = keys[0];
            candidate.insert(k, stock[&k] + 1);
        }
    }
    candidate
}

fn context(
    base: &Coefficients,
    alt: &Coefficients,
    rows: &[Row],
    target: Row,
    rng: &mut Rng,
) -> ([Coefficients; 2], Vec<Row>) {
    let mask: Vec<_> = rows
        .iter()
        .copied()
        .filter(|&r| r != target && rng.next().is_multiple_of(COIN))
        .collect();
    let mut left = base.clone();
    for (&k, w) in &mut left {
        if mask.contains(&k.0) {
            *w = alt[&k];
        }
    }
    let mut right = left.clone();
    for (&k, w) in &mut right {
        if k.0 == target {
            *w = alt[&k];
        }
    }
    ([left, right], mask)
}

pub(super) fn traced(model: SearchModel, seen: Arc<Mutex<Seen>>) -> SearchModel {
    let expected = model.coefficients();
    // Replay the default priorities. Presence of this callback also prevents
    // a cached saturation from hiding a choice on a subsequent arm.
    model
        .with_scheduler(|batch| batch.iter().map(|x| x.score).collect())
        .observe(move |obs| {
            let row = obs.site.row();
            let mut seen = seen.lock().expect("poisoned trace");
            let n = seen.entry(row).or_default();
            if *n == 0 {
                assert_eq!(obs.columns.len(), obs.weights.len());
                for (&c, &w) in obs.columns.iter().zip(obs.weights) {
                    assert_eq!(
                        expected.get(&(row, c)),
                        Some(&w),
                        "observer saw stale {row}.{c}"
                    );
                }
            }
            *n += 1;
        })
}

pub(super) fn fs_median(samples: &[f64]) -> i128 {
    let mut v = samples
        .iter()
        .map(|ns| {
            assert!(ns.is_finite() && *ns > 0.0 && *ns < 1e12, "invalid ns {ns}");
            let fs = (ns * 1e6).round() as i128;
            assert!(fs > 0, "measurement below resolution");
            fs
        })
        .collect::<Vec<_>>();
    v.sort_unstable();
    let n = v.len();
    (v[n / 2] + v[(n - 1) / 2]) / 2
}
fn backward(times: [i128; 2]) -> i128 {
    times[1] - times[0]
}

struct Trial {
    visits: [Seen; 2],
    // None indicates duplicate image and inputs, with exact zero gradient.
    times: Option<[i128; 2]>,
}
impl Trial {
    fn delta(&self) -> i128 {
        self.times.map_or(0, backward)
    }
    fn hit(&self, row: Row) -> bool {
        self.visits.iter().any(|s| s.contains_key(row))
    }
}

struct Lab {
    attention: bool,
    replay: replay::Replay,
    suite: Corpus,
    log: File,
    rounds: usize,
}
struct Measurement {
    seed: u64,
    rounds: usize,
    info: serde_json::Value,
}

impl Lab {
    // Intervene on the two values of a column of the hard selector.
    // The same direction must be present in the training and inference paths.
    fn arm(&self, i: usize, table: &Coefficients, trace: Arc<Mutex<Seen>>) -> SearchModel {
        let prior = self.suite.prior(i);
        let model = traced(install_on(prior, table), trace);
        if !self.attention {
            return model;
        }
        let base = platform_search_model().coefficients();
        pixelflow_pipeline::dag_attention::live(model, |row| {
            table.iter().any(|(k, v)| k.0 == row && *v != base[k])
        })
    }

    fn trial(
        &mut self,
        i: usize,
        tables: [&Coefficients; 2],
        Measurement { seed, rounds, info }: Measurement,
    ) -> Trial {
        let seed = seed >> 1;
        let name = self.suite.name(i).to_owned();
        if let Some(trial) = self.replay.trial(&name, seed, &info, &mut self.log) {
            return trial;
        }
        let traces = [(); 2].map(|_| Arc::new(Mutex::new(Seen::new())));
        let models = [0, 1].map(|arm| self.arm(i, tables[arm], traces[arm].clone()));
        eprintln!("{name} seed={seed} {info}");
        let Pair {
            samples,
            identical,
            changed_outputs,
        } = self.suite.pair(i, [&models[0], &models[1]], seed, rounds);
        let visits = traces.map(|t| t.lock().unwrap().clone());
        assert!(
            visits.iter().all(|v| !v.is_empty()),
            "missing trace on {name}"
        );
        let times = if identical {
            assert_eq!(changed_outputs, 0, "duplicate output mismatch");
            None
        } else {
            assert!(samples.iter().all(|s| s.len() == rounds), "missing timings");
            Some(samples.each_ref().map(|s| fs_median(s)))
        };
        let trial = Trial { visits, times };
        writeln!(
            self.log,
            "{}",
            json!({"case":name,"info":info,"seed":seed,"visits":trial.visits,
            "identical":identical,"changed_outputs":changed_outputs,"samples_ns":samples,
            "median_fs":times,"gradient_fs":trial.delta()})
        )
        .unwrap();
        trial
    }
}

fn held_out(name: &str) -> bool {
    matches!(
        name,
        "waves_3"
            | "redundant"
            | "invariant48_hot"
            | "rows/nested_ring"
            | "rows/circle_field"
            | "pixels/terraces"
            | "sequence/light"
            | "probe/sheet"
            | "frame/twin"
    )
}

pub struct Setup<'a> {
    pub mode: &'a str,
    pub seed: u64,
    pub epochs: usize,
    pub cases: usize,
    pub rounds: usize,
    pub directions: Option<&'a Path>,
}

pub fn run(dir: &Path, setup: Setup<'_>) {
    fit(dir, setup, replay::Replay::default());
}

fn fit(
    dir: &Path,
    Setup {
        mode,
        seed,
        epochs,
        cases,
        rounds,
        directions,
    }: Setup<'_>,
    replay: replay::Replay,
) {
    assert!(epochs > 0 && cases > 0 && rounds >= 4);
    let matched = mode == "collect-matched";
    assert!(
        matched || directions.is_none(),
        "fixed proposals require matched collection"
    );
    assert!(matched || matches!(mode, "legacy" | "first" | "second" | "attention"));
    if matched || matches!(mode, "second" | "attention") {
        assert_eq!(rounds % 4, 0, "quartets require balanced timing rounds");
    }
    let use_dependencies = replay.dependencies();
    create_dir(dir).expect("use a fresh output directory");
    let mut rng = Rng(seed);
    if matched || mode == "attention" {
        assert_eq!(
            epochs, 1,
            "one complete intervention round per attention bank"
        );
    }
    let endpoints = directions.map(super::factorial::checkpoint);
    let revision = replay
        .schema()
        .or_else(|| endpoints.as_ref().map(schema))
        .unwrap_or_else(DecisionSchema::current);
    let mut lab = Lab {
        attention: matched || mode == "attention",
        replay,
        suite: Corpus::new(
            revision,
            Suites {
                probes: mode != "legacy",
                packed: matched,
            },
        ),
        log: File::create_new(dir.join("trace.jsonl")).unwrap(),
        rounds,
    };
    let mut extra_rng = Rng(seed ^ 0x18d903bc);
    let stock = revision.project(platform_search_model().coefficients());
    let rows: Vec<Row> = stock
        .keys()
        .map(|k| k.0)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if let Some(alt) = &endpoints {
        assert!(
            stock.keys().eq(alt.keys()),
            "directions use a different schema"
        );
    }
    write_table(&dir.join("stock.tsv"), &stock);
    let mut pool: BTreeMap<Row, Vec<usize>> = rows.iter().map(|&r| (r, vec![])).collect();
    let mut validate = vec![];
    let mut train = vec![];
    for i in 0..lab.suite.len() {
        if held_out(lab.suite.name(i)) {
            validate.push(i);
            continue;
        }
        train.push(i);
        let t = lab.trial(
            i,
            [&stock, &stock],
            Measurement {
                seed: if lab.suite.name(i).starts_with("probe/") {
                    extra_rng.next()
                } else {
                    rng.next()
                },
                rounds: 4,
                info: json!({"stage":"census"}),
            },
        );
        assert!(
            t.times.is_none(),
            "stock arms compiled differently on {}",
            lab.suite.name(i)
        );
        assert_eq!(
            t.visits[0],
            t.visits[1],
            "non-repeatable decisions on {}",
            lab.suite.name(i)
        );
        for &row in t.visits[0].keys() {
            pool.get_mut(row).expect("unregistered decision").push(i);
        }
    }
    // Stock register reuse can eliminate every move. Hold a legal second
    // reuse policy fixed on both sides when probing this conditional decision.
    let mut exposure = stock.clone();
    *exposure.get_mut(&("allocation.reuse", "home")).unwrap() = 2;
    let movement = "allocation.move_order";
    // A dormant row is still eligible for discovery alongside a row that
    // could enable it. Keep the stock reuse setting in every matched arm.
    let reachable = pool.values().filter(|p| !p.is_empty()).count();
    if matched && pool[movement].is_empty() {
        eprintln!("move ordering dormant at stock, probing on reuse sites");
        pool.insert(movement, pool["allocation.reuse"].clone());
    }
    let conditional = !matched && pool[movement].is_empty();
    if conditional {
        for &i in &train {
            if !pool["allocation.reuse"].contains(&i) {
                continue;
            }
            let t = lab.trial(
                i,
                [&exposure, &exposure],
                Measurement {
                    seed: if lab.suite.name(i).starts_with("probe/") {
                        extra_rng.next()
                    } else {
                        rng.next()
                    },
                    rounds: 4,
                    info: json!({"stage":"exposure","reuse_home":2}),
                },
            );
            assert!(t.times.is_none(), "conditional arm failed to replicate");
            if t.hit(movement) {
                pool.get_mut(movement).unwrap().push(i);
            }
        }
    }
    let rows = if matched {
        rows.into_iter().filter(|r| !budget(r)).collect::<Vec<_>>()
    } else {
        rows
    };
    let mut report = json!({"mode":mode,"epochs":epochs,"seed":seed,"contexts":cases,"rounds":lab.rounds,
        "coin_denominator":if matched { None } else { Some(COIN) },"eligible":pool,
        "training":train.iter().map(|&i|lab.suite.name(i)).collect::<Vec<_>>(),
        "validation":validate.iter().map(|&i|lab.suite.name(i)).collect::<Vec<_>>()});
    if use_dependencies {
        report["pair_evidence"] = json!(1);
    }
    if matched {
        report["packed_frames"] = json!(true);
        report["frame_interactions"] =
            json!(pixelflow_codegen::platform_frame_model().interaction_count());
    }
    if directions.is_some() {
        report["fixed_directions"] = json!(true);
    }
    writeln!(
        File::create_new(dir.join("setup.json")).unwrap(),
        "{report}"
    )
    .unwrap();
    lab.replay.check(&dir.join("stock.tsv"));
    lab.replay.check(&dir.join("setup.json"));
    println!(
        "Stock census reached {reachable}/{} rows on {} kernels, {} adjustable",
        pool.len(),
        train.len(),
        rows.len()
    );
    if mode != "legacy" {
        let missing: Vec<_> = pool
            .iter()
            .filter(|(_, cases)| cases.is_empty())
            .map(|(&r, _)| r)
            .collect();
        assert!(
            missing.is_empty(),
            "unexposed decision rows (include Metal): {missing:?}"
        );
    }
    let mut pair_rng = Rng(seed ^ 0x3241fed2);
    let mut current = stock.clone();
    let mut checkpoints = vec![];
    for epoch in 0..epochs {
        // Import only endpoint values. The current run owns the context,
        // budget, visited sites, timings and every accept/reject decision.
        let alt = if let Some(mut saved) = endpoints.clone() {
            for (&k, v) in &mut saved {
                if budget(k.0) {
                    *v = stock[&k];
                }
            }
            for r in &rows {
                assert!(
                    saved.iter().any(|(k, v)| k.0 == *r && stock[k] != *v),
                    "missing endpoint for {r}"
                );
            }
            saved
        } else {
            proposal(&current, &rows, &mut rng)
        };
        write_table(&dir.join(format!("proposal-{epoch}.tsv")), &alt);
        lab.replay.check(&dir.join(format!("proposal-{epoch}.tsv")));
        let mut projected = current.clone();
        let mut decisions = vec![];
        let mut affected = BTreeSet::new();
        let mut deps = Dependencies::default();
        let mut order = rows.clone();
        rng.shuffle(&mut order);
        for target in order {
            let mut inputs = pool[target].clone();
            let n = if inputs.is_empty() {
                inputs = train.clone();
                1
            } else {
                cases
            };
            rng.shuffle(&mut inputs);
            let mut updates = 0;
            let mut reached = 0;
            let mut diff = 0;
            let mut grad = 0_i128;
            let mut mass = 0_i128;
            for &i in inputs.iter().take(n) {
                let ([mut a, mut b], mask) = if matched {
                    let mut right = current.clone();
                    for (&key, value) in &mut right {
                        if key.0 == target {
                            *value = alt[&key];
                        }
                    }
                    ([current.clone(), right], Vec::new())
                } else {
                    context(&current, &alt, &rows, target, &mut rng)
                };
                let expose = target == movement && conditional;
                if expose {
                    for table in [&mut a, &mut b] {
                        *table.get_mut(&("allocation.reuse", "home")).unwrap() = 2;
                    }
                }
                let t = lab.trial(i, [&a, &b], Measurement {seed:rng.next(), rounds, info:json!({"stage":"gradient","epoch":epoch,"row":target,"mask":mask,"condition_home":expose})});
                if use_dependencies {
                    deps.record(
                        Contrast {
                            source: (target, ""),
                            case: i,
                            identical: t.times.is_none(),
                            counts: t.visits.each_ref(),
                        },
                        |_| false,
                    );
                }
                reached += usize::from(t.hit(target));
                if let Some([base, _]) = t.times {
                    assert!(
                        t.hit(target),
                        "image changed but no trace for {target} on {}",
                        lab.suite.name(i)
                    );
                    affected.insert((target, i));
                    grad += t.delta();
                    mass += base;
                    diff += 1;
                    updates += usize::from(t.delta() < 0);
                }
            }
            // Project the joint derivative onto the row segment endpoints.
            // Require a majority of independent non-replica improvements,
            // and a 1% margin across the affected examples.
            let apply = grad * 100 < -mass && updates * 2 > diff;
            if apply {
                for (&key, value) in &mut projected {
                    if key.0 == target {
                        *value = alt[&key];
                    }
                }
            }
            decisions.push(json!({"row":target,"attempts":n.min(inputs.len()),"reached":reached,
                "distinct":diff,"wins":updates,"gradient_sum_fs":grad,"base_fs":mass,"applied":apply}));
        }
        if matched || matches!(mode, "second" | "attention") {
            let step = second::Step {
                dir,
                epoch,
                train: &train,
                rows: &rows,
                pool: &pool,
                changed: &affected,
                deps: &deps,
                cases,
                current: &current,
                alt: &alt,
                conditional,
            };
            if matched {
                let confirmed = step.discover(&mut lab, &mut pair_rng);
                lab.replay.finish();
                lab.log.sync_all().unwrap();
                let result = json!({"confirmed":confirmed,"free":rows,"epoch":epoch});
                writeln!(
                    File::create_new(dir.join("collected.json")).unwrap(),
                    "{result}"
                )
                .unwrap();
                println!(
                    "Collected {} free rows and {} confirmed pair directions",
                    rows.len(),
                    confirmed.len()
                );
                return;
            }
            projected = step.project(&mut lab, &projected, &mut pair_rng);
        }
        let path = dir.join(format!("epoch-{epoch}.tsv"));
        write_table(&path, &projected);
        let changed = decisions.iter().filter(|d| d["applied"] == true).count();
        writeln!(
            File::create_new(dir.join(format!("decisions-{epoch}.json"))).unwrap(),
            "{}",
            json!(decisions)
        )
        .unwrap();
        println!("Epoch {epoch} proposed {changed} first-order row updates");
        checkpoints.push(projected.clone());
        current = projected;
    }
    // Recompile the whole joint policy. Select by mean normalized time on
    // validation kernels reserved before the first update. Include replicas.
    assert!(!validate.is_empty());
    let mut best = stock.clone();
    let mut best_loss = 0;
    let mut choice = None;
    let mut losses = vec![];
    for (epoch, checkpoint) in checkpoints.iter().enumerate() {
        let mut ppm = 0_i128;
        for &i in &validate {
            let t = lab.trial(
                i,
                [&stock, checkpoint],
                Measurement {
                    seed: rng.next(),
                    rounds: rounds.max(24),
                    info: json!({"stage":"validation","epoch":epoch}),
                },
            );
            if let Some([base, _]) = t.times {
                ppm += 1_000_000 * t.delta() / base;
            }
        }
        losses.push(ppm);
        if ppm < best_loss {
            best_loss = ppm;
            best = checkpoint.clone();
            choice = Some(epoch);
        }
    }
    lab.replay.finish();
    lab.log.sync_all().unwrap();
    let selection = json!({"validation_sum_ppm":losses,"selected_epoch":choice,
        "changed_coefficients":best.iter().filter(|(k,v)|stock[*k]!=**v).count()});
    writeln!(
        File::create_new(dir.join("selection.json")).unwrap(),
        "{selection}"
    )
    .unwrap();
    write_table(&dir.join("frozen.tsv"), &best);
    println!("Frozen table control {selection}");
    if mode == "attention" {
        drop(lab);
        learn(dir, &dir.join("heads"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unrestricted_effort_charges_more_and_fixed_proposals_preserve_all_budgets() {
        let effort = Site::ExtractionWork.row();
        let base = platform_search_model().coefficients();
        assert!(budget(effort));
        assert!(base.keys().any(|key| key.0 == effort));
        for &revision in DecisionSchema::ALL {
            let stock = revision.project(base.clone());
            let rows: Vec<_> = stock
                .keys()
                .map(|k| k.0)
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            let free: Vec<_> = rows.iter().copied().filter(|r| !budget(r)).collect();
            let fixed = proposal(&stock, &free, &mut Rng(42));
            let unrestricted = proposal(&stock, &rows, &mut Rng(42));
            for (key, &price) in &stock {
                if budget(key.0) {
                    assert_eq!(fixed[key], price);
                }
                if key.0 == effort {
                    assert!(price > 0);
                    assert_eq!(unrestricted[key], 2 * price);
                }
            }
            assert_eq!(schema(&fixed), revision);
            assert_eq!(schema(&unrestricted), revision);
        }
    }

    #[test]
    fn unlocking_an_expensive_first_step_gets_credit() {
        // First bit by itself costs 2. With the next bit set it saves 30.
        let loss = |a: usize, b: usize| [[100, 100], [102, 70]][a][b];
        let expectation = |x: i128, y: i128| {
            (COIN as i128 - x) * ((COIN as i128 - y) * loss(0, 0) + y * loss(0, 1))
                + x * ((COIN as i128 - y) * loss(1, 0) + y * loss(1, 1))
        };
        let grad = 7 * backward([loss(0, 0), loss(1, 0)]) + backward([loss(0, 1), loss(1, 1)]);
        assert!(grad < 0);
        assert_eq!(expectation(2, 1) - expectation(1, 1), grad);
    }
    #[test]
    fn matched_controls_differ_in_exactly_the_target_row() {
        let base = platform_search_model().coefficients();
        let rows: Vec<_> = base
            .keys()
            .map(|k| k.0)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        assert_eq!(schema(&base), DecisionSchema::current());
        let mut rng = Rng(42);
        let next = proposal(&base, &rows, &mut rng);
        for &target in &rows {
            let ([a, b], mask) = context(&base, &next, &rows, target, &mut rng);
            assert!(!mask.contains(&target));
            let changed: BTreeSet<_> = a.keys().filter(|k| a[*k] != b[*k]).map(|k| k.0).collect();
            assert_eq!(changed, BTreeSet::from([target]));
            install(&a);
            install(&b);
        }
    }
}
