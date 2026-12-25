//! Use the mixed derivative to nominate edits. The only update objective is
//! the observed cost of changing the complete current policy on the corpus.
use super::*;

const REPEATS: usize = 3;
const MIN_SUM_PPM: i128 = 20_000;

#[derive(Debug)]
struct Move {
    rows: Direction,
    bit: usize,
    gain: i64,
}

fn proposals(q: &[Query], factors: &[Factor]) -> Vec<Move> {
    // Each measured corner belongs to one candidate direction. In particular
    // the gain of (x,y) is not a sum of observations of (x,z) and (y,w).
    let mut directions = BTreeMap::new();
    for &a in factors {
        let entries = directions.entry((a.x, a.y)).or_insert_with(BTreeMap::new);
        let gain = a.gain(0, [true, a.y.is_some()]);
        assert!(
            entries.insert(a.case, gain).is_none(),
            "duplicate case credit"
        );
    }
    directions.retain(|_, v| v.values().any(|&g| g > 0));
    if directions.is_empty() {
        return vec![];
    }
    let basis = queries(q);
    let supports = Supports::new(&basis, Objective::Nomination);
    let mut product = Signed::new(directions.len(), &supports.masks, Prices::default());
    let mut g = vec![
        0;
        directions
            .len()
            .checked_mul(q.len())
            .expect("nomination shape")
    ];
    for (row, observed) in directions.values().enumerate() {
        for (&i, &v) in observed {
            assert!(i < q.len(), "unknown training input");
            g[row * q.len() + i] = v;
        }
    }
    let schedule = product.replace(&g);
    if std::env::var_os("PF_PATH_AUDIT").is_some() {
        eprintln!("FIT_NOMINATE {schedule:?}");
    }
    let mut edits = vec![];
    for (row, (rows, observed)) in directions.into_iter().enumerate() {
        let (gain, _, Reverse(bit)) = supports
            .bits
            .iter()
            .zip(product.row(row))
            .map(|(&(bit, n), &gain)| (gain, Reverse(n), Reverse(bit)))
            .max()
            .expect("no distinguishing structural inputs");
        let gain = gain.max(
            observed
                .values()
                .copied()
                .try_fold(0i64, i64::checked_add)
                .expect("bias gain overflow"),
        );
        edits.push(Move { rows, bit, gain });
    }
    edits.sort_by_key(|m| (Reverse(m.gain), m.rows));
    edits
}

fn median3(mut x: [i128; REPEATS]) -> i128 {
    x.sort_unstable();
    x[1]
}

fn advancing(gains: [[i128; REPEATS]; 2]) -> Option<usize> {
    // Bias is arm zero and wins exact ties. Two independent repetitions
    // must clear the same aggregate margin used by the static projector.
    let [a, b] = gains.map(median3);
    (a.max(b) > MIN_SUM_PPM).then_some(usize::from(b > a))
}

fn changed(incumbent: &Policy, labels: &[&str], bit: usize) -> Policy {
    let mut p = incumbent.clone();
    assert!(p.fixed_caps && p.live_keys);
    for &r in labels {
        assert!(
            !pixelflow_pipeline::dag_attention::budget(r),
            "frozen budget edit"
        );
        p.columns.get_mut(r).expect("unknown selector").flip(bit);
    }
    p
}

struct Trials<'a> {
    suite: &'a mut Corpus,
    cases: &'a [usize],
    queries: &'a [Query],
    projections: [pixelflow_codegen::dag_attention::batch::Projector<'a>; 2],
    rng: Rng,
    log: File,
    rounds: usize,
}

struct Comparison<'a> {
    bit: Option<usize>,
    stage: &'a str,
    step: usize,
    repeat: usize,
}

impl Trials<'_> {
    fn compare(
        &mut self,
        current: &Policy,
        next: &Policy,
        Comparison {
            bit,
            stage,
            step,
            repeat,
        }: Comparison<'_>,
    ) -> i128 {
        assert!(current.fixed_caps && next.fixed_caps);
        assert_eq!(self.cases.len(), self.queries.len(), "truncated query set");
        let mut gain = 0;
        let [left, right] = &mut self.projections;
        let base = left.project(current);
        let candidate = right.project(next);
        for (case, (&i, &q)) in self.cases.iter().zip(self.queries).enumerate() {
            // Both columns in a mixed update flip on exactly this support.
            // Outside it even the rule/binding callback gates are identical.
            if bit.is_some_and(|b| !support(q, b)) {
                continue;
            }
            let prior = self.suite.prior(i);
            let models = [base(case, prior), candidate(case, prior)];
            let seed = self.rng.next() >> 7;
            let Pair {
                samples,
                identical,
                changed_outputs,
            } = self.suite.pair(i, models.each_ref(), seed, self.rounds);
            let ppm = if identical {
                assert_eq!(changed_outputs, 0, "identical program changed outputs");
                0
            } else {
                assert!(
                    samples.iter().all(|v| v.len() == self.rounds),
                    "incomplete measurement"
                );
                let [a, b] = samples.each_ref().map(|v| fs_median(v));
                1_000_000 * (a - b) / a
            };
            gain += ppm;
            writeln!(
                self.log,
                "{}",
                json!({"case":self.suite.name(i),"step":step,"stage":stage,"repeat":repeat,
                "bit":bit, "seed":seed, "identical":identical,"changed_outputs":changed_outputs,
                "samples_ns":samples,"gain_ppm":ppm})
            )
            .unwrap();
        }
        gain
    }
}

pub(super) struct Data<'a> {
    pub(super) queries: &'a [Query],
    pub(super) factors: &'a [Factor],
    pub(super) train: &'a [usize],
    pub(super) valid: &'a [usize],
}

pub(super) struct Session<'a> {
    pub(super) dir: &'a Path,
    pub(super) suite: &'a mut Corpus,
    pub(super) seed: u64,
    pub(super) rounds: usize,
}

pub(super) fn fit(
    mut policy: Policy,
    Data {
        queries: q,
        factors: f,
        train,
        valid,
    }: Data<'_>,
    Session {
        dir,
        suite,
        seed,
        rounds,
    }: Session<'_>,
) {
    assert_eq!(q.len(), train.len());
    let stock = policy.clone();
    let rows: Vec<_> = policy.columns.keys().cloned().collect();
    let moves = proposals(q, f);
    println!(
        "Comparing {} directions on {} training inputs",
        moves.len(),
        q.len()
    );
    let mut decisions = File::create_new(dir.join("updates.jsonl")).unwrap();
    let train_batch = Batch::new(q);
    let mut trials = Trials {
        suite,
        cases: train,
        queries: q,
        projections: std::array::from_fn(|_| train_batch.projector(rows.len(), Prices::default())),
        rng: Rng(seed ^ 0xb9730c41),
        log: File::create_new(dir.join("comparisons.jsonl")).unwrap(),
        rounds,
    };
    for (step, m) in moves.into_iter().enumerate() {
        let labels: Vec<_> = std::iter::once(m.rows.0)
            .chain(m.rows.1)
            .map(|r| rows[r].as_str())
            .collect();
        let bits = [BIAS, m.bit];
        let arms = bits.map(|bit| changed(&policy, &labels, bit));
        let mut gains = [[0; REPEATS]; 2];
        let [bias, direction] = &mut gains;
        for (repeat, (bias, direction)) in bias.iter_mut().zip(direction).enumerate() {
            let row = [bias, direction];
            for slot in 0..2 {
                let arm = slot ^ ((step + repeat) & 1);
                *row[arm] = trials.compare(
                    &policy,
                    &arms[arm],
                    Comparison {
                        bit: Some(bits[arm]),
                        stage: "update",
                        step,
                        repeat,
                    },
                );
            }
        }
        let accepted = advancing(gains);
        if let Some(arm) = accepted {
            policy = arms[arm].clone();
        }
        let decision = json!({"step":step,"rows":labels,"proposed_gain":m.gain,"bits":bits,
            "gains_ppm":gains,"accepted_bit":accepted.map(|arm|bits[arm])});
        println!("{decision}");
        writeln!(decisions, "{decision}").unwrap();
        decisions.sync_all().unwrap();
    }
    policy.save(&dir.join("dag.json"));
    let mut blind = policy.clone();
    for c in blind.columns.values_mut() {
        c.bits.fill(0);
    }
    blind.save(&dir.join("blind.json"));
    // Fresh end-to-end checks. Neither the validation results nor the
    // final training-set comparison can change the saved model.
    trials.rounds = rounds.max(24);
    let total = trials.compare(
        &stock,
        &policy,
        Comparison {
            bit: None,
            stage: "complete",
            step: 0,
            repeat: 0,
        },
    );
    println!(
        "Frozen training mean gain {} ppm",
        total / train.len() as i128
    );
    trials.log.sync_all().unwrap();
    let vq: Vec<_> = valid.iter().map(|&i| trials.suite.query(i)).collect();
    let valid_batch = Batch::new(&vq);
    let mut validation = Trials {
        suite: trials.suite,
        cases: valid,
        queries: &vq,
        projections: std::array::from_fn(|_| valid_batch.projector(rows.len(), Prices::default())),
        rng: Rng(seed ^ 0x73612a56),
        log: File::create_new(dir.join("validation.jsonl")).unwrap(),
        rounds: rounds.max(24),
    };
    for (label, candidate) in [("dag", &policy), ("blind", &blind)] {
        let gain = validation.compare(
            &stock,
            candidate,
            Comparison {
                bit: None,
                stage: label,
                step: 0,
                repeat: 0,
            },
        );
        println!(
            "{label} validation mean gain {} ppm",
            gain / valid.len() as i128
        );
    }
    validation.log.sync_all().unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joint_direction_does_not_inherit_a_penalty_measured_with_its_partner_off() {
        let mut q = [[0; 8]; 2];
        q[0][0] = 1;
        let win = Factor {
            case: 0,
            x: 2,
            y: Some(3),
            bad: 7,
            weight: 150_000,
        };
        let loss = Factor {
            case: 0,
            x: 2,
            y: None,
            bad: 10,
            weight: 300_000,
        };
        let unrelated = Factor {
            case: 0,
            x: 1,
            y: Some(2),
            bad: 14,
            weight: 900_000,
        };
        let proposed = proposals(&q, &[win, loss, unrelated]);
        assert_eq!(proposed.len(), 1);
        assert_eq!(proposed[0].rows, (2, Some(3)));
        assert_eq!((proposed[0].gain, proposed[0].bit), (150_000, 0));
    }

    #[test]
    fn one_outlier_or_a_loss_on_the_combined_policy_cannot_force_acceptance() {
        assert_eq!(advancing([[999_999, 0, -100_000], [1, -1, 0]]), None);
        assert_eq!(
            advancing([[99_000, 0, 31_000], [41_000, -1, 43_000]]),
            Some(1)
        );
        assert_eq!(advancing([[40_000; 3]; 2]), Some(0));
    }
}
