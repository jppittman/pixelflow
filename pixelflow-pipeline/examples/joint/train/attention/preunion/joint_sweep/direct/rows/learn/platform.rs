//! Joint platform and attention fitting. A price with a conditional gate
//! or two rows with one learned condition share the same trial budget.
mod pairs;
use super::price::{self, Axes, Fit, PASSES, Price, SEED, Window, columns};
use super::*;
use pixelflow_codegen::dag_attention::local::platform::{Joint, Switch};
const CONTEXTS: usize = 5;

struct ProbePair<'a> {
    row: &'a str,
    x: &'a Coordinate,
    y: &'a Coordinate,
}

impl<'a> ProbePair<'a> {
    fn choose(s: &'a Support, pass: usize) -> Option<Self> {
        let n = s.keys.len();
        for offset in 0..n {
            let x = &s.keys[(offset + 2 * pass) % n];
            if let Some(y) = s.keys.iter().find(|y| y.scope == x.scope && y.key != x.key) {
                return Some(Self { row: &s.row, x, y });
            }
        }
        None
    }

    fn sites(&self, rng: &mut Rng) -> Vec<usize> {
        let mut both: Vec<_> = self
            .x
            .present
            .intersection(&self.y.present)
            .copied()
            .collect();
        let mut rest: Vec<_> = self
            .x
            .present
            .symmetric_difference(&self.y.present)
            .copied()
            .collect();
        rng.shuffle(&mut both);
        rng.shuffle(&mut rest);
        if both.is_empty() {
            let opposite = rest
                .iter()
                .position(|i| self.x.present.contains(i) != self.x.present.contains(&rest[0]))
                .expect("missing alternate probe");
            rest.swap(1, opposite);
        }
        both.extend(rest);
        both.truncate(CONTEXTS);
        assert!(!both.is_empty(), "empty joint intervention");
        both
    }

    fn interaction(&self, policy: &Joint, price: &Price) -> Switch {
        let (column, old) = &policy.prices[price.column];
        let (old, new) = (*old, price.value);
        assert_ne!(old, new);
        let bit = (old ^ new).trailing_zeros();
        let mut probes = [self.x.key.clone(), self.y.key.clone()];
        // Choose the column from the actual price at inference. With the
        // old price the first probe in the sampled pair is the one active.
        if old & (1usize << bit) != 0 {
            probes.swap(0, 1);
        }
        Switch {
            row: self.row.into(),
            scope: self.x.scope.clone(),
            column: column.clone(),
            bit,
            probes,
        }
    }
}

struct Edit<'a> {
    term: &'a Switch,
    active: Axes,
}

fn alternatives(p: &Joint, price: Price, edit: Edit<'_>) -> [Joint; 4] {
    let Edit { term, active } = edit;
    std::array::from_fn(|k| {
        // A frozen group cannot affect even the normalization of another
        // group's timing label. Repeat the reachable corners only.
        let k = k & active as usize;
        let mut q = p.clone();
        if k & 1 != 0 {
            q.prices[price.column].1 = price.value;
        }
        if k & 2 != 0 {
            if let Some(i) = q.interactions.iter().position(|t| t == term) {
                q.interactions.remove(i);
            } else {
                q.interactions.push(term.clone());
            }
        }
        q
    })
}

// Keep the fitted operation prices. Swapping the two probes when a bit
// differs makes the selector see the original bit at that switch only.
fn clamped(policy: &Joint, stock: &Joint) -> Joint {
    let mut result = policy.clone();
    for term in &mut result.interactions {
        let (i, (_, current)) = policy
            .prices
            .iter()
            .enumerate()
            .find(|(_, (name, _))| name == &term.column)
            .expect("unknown interaction price");
        let (name, original) = &stock.prices[i];
        assert_eq!(name, &term.column, "mismatched platform vectors");
        if ((current ^ original) >> term.bit) & 1 != 0 {
            term.probes.swap(0, 1);
        }
    }
    result
}

pub(in super::super) fn fit(dir: &Path, active: Axes, rank: Option<&Arc<Rank>>) {
    let cases = cases_at(
        dir,
        if rank.is_some() {
            census::RANKED
        } else {
            census::PLATFORM
        },
    );
    let mut bank = price::batch(dir, &cases, Job { rank });
    let mask = pixelflow_codegen::packed::projection::Masks::new(1, cases.len(), |_, _| true);
    let mut objective = objective::Objective::new(&mask);

    let base = Joint::new(if rank.is_some() {
        load(dir, "rows-static.json")
    } else {
        blank()
    });
    drop(base.static_model());
    let mut policy = base.clone();
    let mut rng = Rng(SEED);
    let mut slots = columns(&base);
    let rows: Vec<_> = base
        .local
        .template
        .columns
        .keys()
        .filter(|r| !budget(r))
        .map(|r| Support::new(r, &cases))
        .collect();
    // Register the vocabulary once. Membership is measured at every actual
    // query during confirmation, including sites the sampled census missed.
    for pass in 0..PASSES {
        for pair in rows.iter().filter_map(|s| ProbePair::choose(s, pass)) {
            for c in [pair.x, pair.y] {
                objective.register(&c.scope, &c.key.path);
            }
        }
    }
    let paired = !matches!(active, Axes::Prices);
    let prior = paired && pairs::prepare(&mut bank, &mut objective);
    save(dir, "platform.json", &base);
    let mut step = 0;
    for pass in 0..PASSES {
        let mut choices: Vec<_> = rows
            .iter()
            .filter_map(|row| {
                let pair = ProbePair::choose(row, pass);
                if pair.is_none() {
                    eprintln!("no distinct observed pair for {}", row.row);
                }
                pair
            })
            .collect();
        assert!(!choices.is_empty() && !slots.is_empty());
        rng.shuffle(&mut slots);
        rng.shuffle(&mut choices);
        let n = slots.len().max(choices.len());
        // Freeze the ranking before measuring this sweep. Calibration and
        // conditional trials each consume one existing four-corner slot.
        // Spend at most half a sweep on calibrating and validating pairs.
        // A prior supplies a first ranking. Otherwise learn it in sweep one.
        let slots_now = if paired && pass == usize::from(!prior) {
            n / 2
        } else {
            0
        };
        let mut jobs = if slots_now > 0 {
            bank.rank_pairs(&rows, slots_now, &mut rng)
        } else {
            Vec::new()
        };
        let mut i = 0;
        while i < n {
            if let Some(job) = jobs.pop() {
                let spent = job.run(
                    &mut bank,
                    &mut objective,
                    pairs::Update {
                        policy: &mut policy,
                        pass,
                        step,
                    },
                );
                i += spent;
                step += spent;
                continue;
            }
            let pair = &choices[i % choices.len()];
            let col = slots[i % slots.len()];
            let (name, old) = &policy.prices[col];
            let price = Price::next(&policy, col, pass);
            let new = price.value;
            let term = pair.interaction(&policy, &price);
            let sites = pair.sites(&mut rng);
            let proposals = alternatives(
                &policy,
                price,
                Edit {
                    term: &term,
                    active,
                },
            );
            writeln!(bank.out,"{}",json!({"step":step,"pass":pass,"column":name,"old":old,"new":new,"switch":term,"sites":sites,"active":active as usize})).unwrap();
            let winner = Window {
                policies: &proposals,
                inputs: &sites,
                fit: Fit::Conditional(active),
            }
            .choose(
                &mut bank,
                &mut objective,
                [(name.as_str(), ""), (&term.row, &term.scope)],
            );
            eprintln!("pass {pass} {i}/{n} {name} {} winner {winner}", term.row);
            policy = proposals[winner].clone();
            step += 1;
            i += 1;
        }
        save(dir, &format!("joint-pass-{pass}.json"), &policy);
    }
    let mut prices = base.clone();
    prices.prices.clone_from(&policy.prices);
    let mut attention = base.clone();
    attention.interactions.clone_from(&policy.interactions);
    attention.local.gates.clone_from(&policy.local.gates);
    save(dir, "prices.json", &prices);
    save(dir, "attention.json", &attention);
    save(dir, "clamped.json", &clamped(&policy, &base));
    let models = [base, prices, attention, policy];
    objective.replay(dir, &mut bank, &models, Fit::Conditional(active));
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn frozen_group_is_unchanged_during_measurement() {
        let initial = Joint::new(blank());
        let col = columns(&initial)[0];
        let (name, _) = &initial.prices[col];
        let probe = Switch {
            row: "costs.extraction.choice".into(),
            scope: "extract".into(),
            column: name.clone(),
            bit: 0,
            probes: [
                Key {
                    path: vec![0],
                    token: 1,
                },
                Key {
                    path: vec![1],
                    token: 1,
                },
            ],
        };
        let p = alternatives(
            &initial,
            Price::next(&initial, col, 0),
            Edit {
                term: &probe,
                active: Axes::Prices,
            },
        );
        assert_ne!(p[1].prices, initial.prices);
        assert!(p.iter().all(|v| v.interactions == initial.interactions));
        let q = alternatives(
            &initial,
            Price::next(&initial, col, 0),
            Edit {
                term: &probe,
                active: Axes::Attention,
            },
        );
        assert!(q.iter().all(|v| v.prices == initial.prices));
        assert_eq!(q[2].interactions, [probe]);
        let mut fitted = q[2].clone();
        fitted.prices[col].1 ^= 1;
        let held = clamped(&fitted, &initial);
        assert_eq!(held.prices, fitted.prices);
        assert_eq!(
            held.interactions[0].probes[1],
            fitted.interactions[0].probes[0]
        );
        assert_eq!(clamped(&held, &initial).interactions, fitted.interactions);
    }

    #[test]
    fn freeze_masks_constrain_accepted_steps() {
        assert_eq!(Axes::Prices.pick([0, 5, 4, 9]), 1);
        assert_eq!(Axes::Attention.pick([0, 5, 4, 9]), 2);
        assert_eq!(Axes::Both.pick([0, -1, -2, 3]), 3);
        assert_eq!(Axes::Both.pick([0, 0, 0, 0]), 0);
    }
}
