//! Cross a platform price with a constant row decision while keeping the
//! edit ranker and actual compile limits fixed. Retain both main effects and
//! their measured interaction on exactly the same complete CPU scenes.
use super::price::{self, Fit, PASSES, Price, SEED, Window, columns};
use super::*;
use pixelflow_codegen::dag_attention::local::platform::Joint;
const CONTEXTS: usize = 4;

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

pub(in super::super) fn fit(dir: &Path) {
    let rank = Rank::load(dir);
    let cases = cases(dir);
    let mut bank = price::batch(dir, &cases, Job { rank: Some(&rank) });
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
        for i in 0..n {
            let (term, available) = &choices[i % choices.len()];
            let col = slots[i % slots.len()];
            let (name, old) = &policy.prices[col];
            let price = Price::next(&policy, col, pass);
            let new = price.value;
            let mut sites = available.clone();
            rng.shuffle(&mut sites);
            sites.truncate(CONTEXTS);
            let proposals = alternatives(&policy, price, term);
            writeln!(bank.out,"{}",json!({"step":step,"pass":pass,"column":name,"old":old,"new":new,"row":term,"sites":sites})).unwrap();
            let winner = Window {
                policies: &proposals,
                inputs: &sites,
                fit: Fit::Static,
            }
            .choose(&mut bank);
            eprintln!("pass {pass} {i}/{n} {name} {} winner {winner}", term.row);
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
    price::replay(&mut bank, &models, Fit::Static);
}

#[cfg(test)]
mod tests {
    use super::price::{Axes, Step, propose};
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
            drop(v.static_model());
        }
        assert_eq!(Axes::Both.pick([0, 0, 0, 0]), 0);
        assert_eq!(Axes::Both.pick([0, -3, -2, 1]), 3);
    }
}
