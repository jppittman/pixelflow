//! Cross a platform price with a constant row decision while keeping the
//! edit ranker and actual compile limits fixed. Retain both main effects and
//! their measured interaction on exactly the same complete CPU scenes.
use super::*;
use pixelflow_codegen::dag_attention::local::platform::Joint;
use pixelflow_ir::PlatformCostVector;

const CONTEXTS: usize = 4;
const PASSES: usize = 2;
const SEED: u64 = 92387;

fn columns(p: &Joint) -> Vec<usize> {
    p.prices
        .iter()
        .enumerate()
        .filter_map(|(i, (name, _))| {
            let allowed = OpKind::from_name(name)
                .is_none_or(|op| PlatformCostVector::is_priced_real_op(op) && op != OpKind::Dwrt);
            allowed.then_some(i)
        })
        .collect()
}

enum Step {
    Raise,
    Lower,
}

struct Price {
    column: usize,
    value: usize,
}

fn propose(old: usize, step: Step) -> usize {
    if old <= 1 || matches!(step, Step::Raise) {
        old.checked_mul(2)
            .expect("platform price overflow")
            .max(old + 1)
    } else {
        old / 2
    }
}

fn alternatives(p: &Joint, price: Price, axis: &Direction) -> [Joint; 4] {
    assert!(
        axis.key.is_none() && !axis.complement,
        "conditional intervention"
    );
    std::array::from_fn(|k| {
        let mut q = p.clone();
        if k & 1 != 0 {
            q.prices[price.column].1 = price.value;
        }
        if k & 2 != 0 {
            axis.toggle(&mut q.local);
        }
        q
    })
}

struct Window<'a> {
    inputs: &'a [usize],
    stage: &'static str,
}

fn compare(bank: &mut Batch<'_>, policies: &[Joint; 4], window: Window<'_>) -> [i64; 4] {
    let Window { inputs, stage } = window;
    let models = policies.each_ref().map(Joint::static_model);
    let mut total = [0i64; 4];
    for &i in inputs {
        let case = &bank.cases[i];
        assert!(!case.auxiliary, "expected complete CPU scenes");
        let seed = bank.next;
        bank.next += 1;
        // Timing uses the production evaluator, without a tracing callback.
        let result = bank.lab.measure(case, &models, Default::default(), seed);
        let gain = gains(result.cost);
        for j in 0..4 {
            total[j] = total[j].checked_add(gain[j]).expect("gain overflow");
        }
        writeln!(
            bank.out,
            "{}",
            json!({"stage":stage,"seed":seed,"name":case.name,"result":result,"gain":gain})
        )
        .unwrap();
    }
    total
}

fn pick(scores: [i64; 4]) -> usize {
    (0usize..4)
        .min_by_key(|&k| (Reverse(scores[k]), k.count_ones(), k))
        .expect("missing incumbent")
}

pub(in super::super) fn fit(dir: &Path) {
    let rank = Rank::load(dir);
    let cases = cases(dir);
    let sources = training();
    assert_eq!(sources.len(), cases.len());
    for (i, (case, src)) in cases.iter().zip(&sources).enumerate() {
        assert!(case.index == i && !case.auxiliary && case.name == src.name);
    }
    let mut bank = Batch {
        lab: Lab {
            job: Job { rank: Some(&rank) },
            sources,
            aux: None,
        },
        cases: &cases,
        next: SEED,
        out: File::create_new(dir.join("joint.jsonl")).expect("fresh fit"),
    };
    let initial = Joint::new(load(dir, "rows-static.json"));
    let _ = initial.static_model();
    let mut base = initial.clone();
    base.local.gates.clear();
    let mut policy = initial.clone();
    let mut rng = Rng(SEED);
    let mut slots = columns(&base);
    // Static choices require a real visit in the appropriate scope, but
    // never depend on an individual path token or graph fingerprint.
    let mut choices = Vec::new();
    for row in base.local.template.columns.keys().filter(|r| !budget(r)) {
        for &scope in Local::scopes(row) {
            let sites: Vec<_> = cases
                .iter()
                .enumerate()
                .filter_map(|(i, c)| {
                    (c.visits.counts.contains_key(row) && c.calls.contains_key(scope)).then_some(i)
                })
                .collect();
            if sites.is_empty() {
                eprintln!("no CPU support for {row} in {scope}");
                continue;
            }
            choices.push((
                Direction {
                    row: row.clone(),
                    scope: scope.into(),
                    key: None,
                    complement: false,
                },
                sites,
            ));
        }
    }
    assert!(!choices.is_empty() && !slots.is_empty());
    save(dir, "platform.json", &base);
    save(dir, "base.json", &base);
    save(dir, "static.json", &initial);
    let mut step = 0;
    for pass in 0..PASSES {
        rng.shuffle(&mut slots);
        rng.shuffle(&mut choices);
        let n = slots.len().max(choices.len());
        for i in 0..n {
            let (term, available) = &choices[i % choices.len()];
            let col = slots[i % slots.len()];
            let (name, old) = &policy.prices[col];
            let direction = if (col + pass).is_multiple_of(2) {
                Step::Raise
            } else {
                Step::Lower
            };
            let new = propose(*old, direction);
            let mut sites = available.clone();
            rng.shuffle(&mut sites);
            sites.truncate(CONTEXTS);
            let proposals = alternatives(
                &policy,
                Price {
                    column: col,
                    value: new,
                },
                term,
            );
            writeln!(bank.out,"{}",json!({"step":step,"pass":pass,"column":name,"old":old,"new":new,"row":term,"sites":sites})).unwrap();
            let scores = compare(
                &mut bank,
                &proposals,
                Window {
                    inputs: &sites,
                    stage: "fit",
                },
            );
            let leader = pick(scores);
            // Only accept improvements that win a second set of timing
            // windows. The selected parameter step remains a joint step.
            let check = if leader != 0 {
                Some(compare(
                    &mut bank,
                    &proposals,
                    Window {
                        inputs: &sites,
                        stage: "repeat",
                    },
                ))
            } else {
                None
            };
            let winner = check.map_or(0, |other| {
                let combined = std::array::from_fn(|k| {
                    if k == 0 || (scores[k] > 0 && other[k] > 0) {
                        scores[k].checked_add(other[k]).expect("total overflow")
                    } else {
                        i64::MIN
                    }
                });
                pick(combined)
            });
            writeln!(
                bank.out,
                "{}",
                json!({"update":winner,"leader":leader,"gain":scores,
                "repeat":check,"mixed_gain":i128::from(scores[3])-i128::from(scores[2])-i128::from(scores[1])})
            )
            .unwrap();
            eprintln!(
                "pass {pass} {i}/{n} {name} {} winner {winner} scores {scores:?}",
                term.row
            );
            policy = proposals[winner].clone();
            step += 1;
        }
        save(dir, &format!("joint-pass-{pass}.json"), &policy);
    }
    let mut prices = base.clone();
    prices.prices.clone_from(&policy.prices);
    let mut fitted = policy.clone();
    fitted.prices.clone_from(&base.prices);
    let mut stack = initial.clone();
    stack.prices.clone_from(&policy.prices);
    save(dir, "prices.json", &prices);
    save(dir, "stack.json", &stack);
    save(dir, "fitted.json", &fitted);
    save(dir, "joint.json", &policy);
    let models = [initial, stack, fitted, policy];
    let all = (0..cases.len()).collect::<Vec<_>>();
    let final_gain = compare(
        &mut bank,
        &models,
        Window {
            inputs: &all,
            stage: "replay",
        },
    );
    eprintln!("training replay on {} scenes {final_gain:?}", all.len());
    bank.out.sync_all().expect("flush contrasts");
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn static_contrast_is_crossed() {
        let p = Joint::new(blank());
        let col = columns(&p)[0];
        let new = propose(p.prices[col].1, Step::Raise);
        let axis = Direction {
            row: "costs.extraction.choice".into(),
            scope: "extract".into(),
            key: None,
            complement: false,
        };
        for (k, v) in alternatives(
            &p,
            Price {
                column: col,
                value: new,
            },
            &axis,
        )
        .iter()
        .enumerate()
        {
            assert_eq!(v.prices[col].1 == new, k & 1 != 0);
            assert_eq!(v.local.gates.len(), k >> 1);
            let _ = v.static_model();
        }
        assert_eq!(pick([0, 0, 0, 0]), 0);
        assert_eq!(pick([0, -3, -2, 1]), 3);
    }
}
