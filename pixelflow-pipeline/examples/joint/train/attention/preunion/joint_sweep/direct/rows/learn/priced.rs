//! Joint price and row interventions. Discovery and confirmation share a
//! compiler, fixed limits, policy context and four-corner timing path.
use super::price::{self, Fit, PASSES, SEED, Step, Window, columns, propose};
use super::*;
use pixelflow_codegen::dag_attention::local::platform::Joint;
const CONTEXTS: usize = 4;

#[derive(Clone, Copy, Serialize)]
enum Axis<'a> {
    Price {
        index: usize,
        name: &'a str,
        up: bool,
    },
    Row(&'a Direction),
}
impl Axis<'_> {
    fn label(&self) -> Control<'_> {
        match self {
            Axis::Price { name, .. } => (name, ""),
            Axis::Row(d) => d.control(),
        }
    }
    fn flip(&self, p: &mut Joint) {
        match self {
            Axis::Price { index, name, up } => {
                let (key, value) = &mut p.prices[*index];
                assert_eq!(key, *name);
                *value = propose(*value, if *up { Step::Raise } else { Step::Lower });
            }
            Axis::Row(d) => {
                assert!(d.key.is_none() && !d.complement, "conditional intervention");
                d.toggle(&mut p.local);
            }
        }
    }
}

fn alternatives(p: &Joint, axes: [Axis; 2]) -> [Joint; 4] {
    assert_ne!(axes[0].label(), axes[1].label());
    std::array::from_fn(|k| {
        let mut q = p.clone();
        for (bit, axis) in axes.iter().enumerate() {
            if k & (1 << bit) != 0 {
                axis.flip(&mut q);
            }
        }
        q
    })
}

struct Discovery<'a> {
    deps: &'a Dependencies,
    cases: usize,
    capacity: usize,
}
type Nomination<'a> = ([Axis<'a>; 2], Vec<usize>, [usize; 5]);
impl Discovery<'_> {
    fn nominate<'a>(&self, axes: &[Axis<'a>], rng: &mut Rng) -> Vec<Nomination<'a>> {
        let labels: Vec<_> = axes.iter().map(Axis::label).collect();
        // Freeze the nominations before this sweep's clocks. At least half
        // the slots still explore price/row pairs as before.
        let ranked = self.deps.ranked(&labels, self.cases);
        let mut nominations = Vec::new();
        for &(x, y, score) in &ranked {
            if nominations.len() == self.capacity {
                break;
            }
            let mut sites = Vec::new();
            for i in 0..self.cases {
                if let Some(signal) = self.deps.signal(labels[x], labels[y], i) {
                    sites.push((Reverse(signal), i));
                }
            }
            rng.shuffle(&mut sites);
            sites.sort_by_key(|s| s.0);
            let pair = [axes[x], axes[y]];
            nominations.push((
                pair,
                sites.into_iter().map(|s| s.1).collect::<Vec<_>>(),
                score,
            ));
        }

        nominations
    }
}

pub(in super::super) fn fit(dir: &Path) {
    let rank = Rank::load(dir);
    let cases = cases(dir);
    let mut bank = price::batch(dir, &cases, Job { rank: Some(&rank) });
    let mask = pixelflow_codegen::packed::projection::Masks::new(1, cases.len(), |_, _| true);
    let mut objective = objective::Objective::new(&mask);

    let initial = Joint::new(load(dir, "rows-static.json"));
    drop(initial.static_model());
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
        let axes: Vec<_> = slots
            .iter()
            .map(|&index| Axis::Price {
                index,
                name: &base.prices[index].0,
                up: matches!(Step::for_pass(index, pass), Step::Raise),
            })
            .chain(choices.iter().map(|(d, _)| Axis::Row(d)))
            .collect();
        let nominations = Discovery {
            deps: &bank.deps,
            cases: cases.len(),
            capacity: n / 2,
        }
        .nominate(&axes, &mut rng);
        if let Some((axes, _, _)) = nominations.first() {
            // Export the leading hypothesis on the original checkpoint for
            // independent measurement. No validation input enters training.
            save(dir, &format!("nominations-{pass}.json"), &nominations);
            for (k, q) in alternatives(&initial, *axes).iter().enumerate() {
                save(dir, &format!("probe-{pass}-{k}.json"), q);
            }
        }
        for i in 0..n {
            let (pair, mut sites, support) = if let Some((pair, sites, score)) = nominations.get(i)
            {
                (*pair, sites.clone(), Some(*score))
            } else {
                let mut sites = choices[i % choices.len()].1.clone();
                rng.shuffle(&mut sites);
                (
                    [axes[i % slots.len()], axes[slots.len() + i % choices.len()]],
                    sites,
                    None,
                )
            };
            sites.truncate(CONTEXTS);
            assert!(!sites.is_empty());
            let proposals = alternatives(&policy, pair);
            let names = pair.each_ref().map(Axis::label);
            writeln!(
                bank.out,
                "{}",
                json!({"step":step,"pass":pass,"axes":pair,"sites":sites,"support":support})
            )
            .unwrap();
            let winner = Window {
                policies: &proposals,
                inputs: &sites,
                fit: Fit::Static,
            }
            .choose(&mut bank, &mut objective, names);
            eprintln!("pass {pass} {i}/{n} {names:?} winner {winner}");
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
    let models = [initial, stack, fitted, policy];
    objective.replay(dir, &mut bank, &models, Fit::Static);
}

#[cfg(test)]
mod tests {
    use super::price::Axes;
    use super::*;
    #[test]
    fn a_masked_pair_needs_a_repeated_terminal_win() {
        let good = gains(regret([50, 50, 50, 20]));
        let bad = gains(regret([50, 50, 50, 55]));
        assert_eq!(Axes::Both.confirmed(good, Some(good)), 3);
        assert_eq!(Axes::Both.confirmed(good, Some(bad)), 0);
        assert_eq!(Axes::Both.confirmed(bad, None), 0);
    }

    #[test]
    fn a_configured_row_can_be_nominated_with_another_row() {
        let rows = ["costs.extraction.choice", "costs.extraction.keep_tree"].map(|row| Direction {
            row: row.into(),
            scope: "extract".into(),
            key: None,
            complement: false,
        });
        let axes = rows.each_ref().map(Axis::Row);
        let mut deps = Dependencies::default();
        let visited = [(rows[1].row.as_str(), 1)].into();
        let empty = BTreeMap::new();
        deps.record(
            Contrast {
                source: axes[0].label(),
                case: 1,
                identical: true,
                counts: [&empty, &visited],
            },
            |_| true,
        );
        let nominations = Discovery {
            deps: &deps,
            cases: 3,
            capacity: 1,
        }
        .nominate(&axes, &mut Rng(SEED));
        assert_eq!(nominations.len(), 1);
        let (pair, sites, histogram) = &nominations[0];
        assert_eq!(sites, &[1]);
        assert_eq!(histogram, &[1, 0, 0, 0, 0]);
        let p = Joint::new(blank());
        for (i, q) in alternatives(&p, *pair).iter().enumerate() {
            assert_eq!(q.prices, p.prices);
            assert_eq!(q.local.gates.len(), i.count_ones() as usize);
            drop(q.static_model());
        }
    }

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
            [
                Axis::Price {
                    index: col,
                    name: &p.prices[col].0,
                    up: true,
                },
                Axis::Row(&axis),
            ],
        )
        .iter()
        .enumerate()
        {
            assert_eq!(v.prices[col].1 == new, k & 1 != 0);
            assert_eq!(v.local.gates.len(), k >> 1);
            drop(v.static_model());
        }
        assert_eq!(Axes::Both.pick([0, 0, 0, 0]), 0);
        assert_eq!(Axes::Both.pick([0, -3, -2, 1]), 3);
    }
}
