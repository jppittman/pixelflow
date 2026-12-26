//! A measured four-corner comparison shared by the two platform fits.
//! Each fit keeps its own graph probes, rewrite order and controls.
use super::*;
use pixelflow_codegen::dag_attention::local::platform::Joint;
use pixelflow_ir::PlatformCostVector;

pub(super) const PASSES: usize = 2;
pub(super) const SEED: u64 = 92387;

pub(super) fn columns(p: &Joint) -> Vec<usize> {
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

pub(super) enum Step {
    Raise,
    Lower,
}

impl Step {
    pub(super) fn for_pass(column: usize, pass: usize) -> Self {
        if (column + pass).is_multiple_of(2) {
            Self::Raise
        } else {
            Self::Lower
        }
    }
}

pub(super) struct Price {
    pub(super) column: usize,
    pub(super) value: usize,
}

pub(super) fn propose(old: usize, step: Step) -> usize {
    if old <= 1 || matches!(step, Step::Raise) {
        old.checked_mul(2)
            .expect("platform price overflow")
            .max(old + 1)
    } else {
        old / 2
    }
}

impl Price {
    pub(super) fn next(policy: &Joint, column: usize, pass: usize) -> Self {
        let step = Step::for_pass(column, pass);
        Self {
            column,
            value: propose(policy.prices[column].1, step),
        }
    }
}

// A frozen axis must disappear before timing, including from the
// normalization against the fastest attainable program.
#[derive(Clone, Copy)]
pub(in super::super) enum Axes {
    Prices = 1,
    Attention = 2,
    Both = 3,
}
impl Axes {
    pub(super) fn pick(self, scores: [i64; 4]) -> usize {
        (0usize..4)
            .filter(|&k| k & self as usize == k)
            .min_by_key(|&k| (Reverse(scores[k]), k.count_ones(), k))
            .expect("missing incumbent")
    }

    pub(super) fn confirmed(self, scores: [i64; 4], check: Option<[i64; 4]>) -> usize {
        assert_eq!(scores[0], 0);
        assert_eq!(
            self.pick(scores) != 0,
            check.is_some(),
            "confirmation window mismatch"
        );
        check.map_or(0, |other| {
            let combined = std::array::from_fn(|k| {
                if k == 0 || (scores[k] > 0 && other[k] > 0) {
                    scores[k].checked_add(other[k]).expect("total overflow")
                } else {
                    i64::MIN
                }
            });
            self.pick(combined)
        })
    }
}

pub(super) fn batch<'a>(dir: &Path, cases: &'a [Case], job: Job<'a>) -> Batch<'a> {
    let sources = training();
    assert_eq!(sources.len(), cases.len(), "incomplete CPU census");
    for (i, (case, src)) in cases.iter().zip(&sources).enumerate() {
        assert!(
            case.index == i && !case.auxiliary && case.name == src.name,
            "wrong CPU scene at index {i}"
        );
    }
    Batch {
        deps: Default::default(),
        lab: Lab {
            job,
            sources,
            aux: None,
        },
        cases,
        next: SEED,
        out: File::create_new(dir.join("joint.jsonl")).expect("fresh fit"),
    }
}

#[derive(Clone, Copy)]
pub(super) enum Fit {
    Static,
    Conditional(Axes),
}

impl Fit {
    fn bind(self, p: &Joint) -> SearchModel {
        match self {
            Self::Static => p.static_model(),
            Self::Conditional(_) => p.model(),
        }
    }
}
pub(super) struct Window<'a> {
    pub(super) policies: &'a [Joint; 4],
    pub(super) inputs: &'a [usize],
    pub(super) fit: Fit,
}

pub(super) enum Stage<'a> {
    Fit([Control<'a>; 2]),
    Repeat,
    Calibrate {
        axes: [Control<'a>; 2],
        reads: &'a Reads,
    },
    Replay,
}

impl Window<'_> {
    pub(super) fn compare(
        &self,
        bank: &mut Batch<'_>,
        stage: Stage<'_>,
    ) -> ([i64; 4], Vec<[i128; 4]>) {
        let (label, axes, capture) = match stage {
            Stage::Fit(axes) => ("fit", Some(axes), None),
            Stage::Repeat => ("repeat", None, None),
            Stage::Calibrate { axes, reads } => ("calibrate", Some(axes), Some((reads, axes))),
            Stage::Replay => ("replay", None, None),
        };
        let models = self.policies.each_ref().map(|p| self.fit.bind(p));
        let mut replay = Vec::new();
        let inputs = self.inputs;
        let mut total = [0i64; 4];
        for &i in inputs {
            let case = &bank.cases[i];
            assert!(!case.auxiliary, "expected complete CPU scenes");
            let seed = bank.next;
            bank.next = bank.next.checked_add(1).expect("seed overflow");
            // Timing uses the production evaluator, without a tracing callback.
            let result = bank.lab.measure(
                case,
                &models,
                Measurement {
                    seed,
                    seen: Default::default(),
                    capture,
                },
            );
            if let Some(axes) = axes {
                result.observe(&mut bank.deps, Intervention { case: i, axes });
            }
            if matches!(stage, Stage::Replay | Stage::Calibrate { .. }) {
                replay.push(medians(result.ids, &result.clocks));
            }
            let gain = gains(result.cost);
            for j in 0..4 {
                total[j] = total[j].checked_add(gain[j]).expect("gain overflow");
            }
            writeln!(
                bank.out,
                "{}",
                json!({"stage":label,"seed":seed,"name":case.name,"result":result,"gain":gain})
            )
            .unwrap();
        }
        (total, replay)
    }

    pub(super) fn choose(
        &self,
        bank: &mut Batch<'_>,
        objective: &mut objective::Objective<'_>,
        names: [Control; 2],
    ) -> usize {
        let active = match self.fit {
            Fit::Static => Axes::Both,
            Fit::Conditional(axes) => axes,
        };
        let scores = self.compare(bank, Stage::Fit(names)).0;
        let leader = active.pick(scores);
        let check = (leader != 0).then(|| self.compare(bank, Stage::Repeat).0);
        let nominee = active.confirmed(scores, check);
        let winner = if nominee != 0
            && objective.confirm(
                bank,
                [0, nominee].map(|k| self.fit.bind(&self.policies[k])),
                [0, nominee].map(|k| &self.policies[k]),
            ) {
            nominee
        } else {
            0
        };
        let mixed = i128::from(scores[3]) - i128::from(scores[2]) - i128::from(scores[1]);
        writeln!(
            bank.out,
            "{}",
            json!({"nominee":nominee,"update":winner,"leader":leader,"gain":scores,
             "repeat":check,"mixed_gain":mixed})
        )
        .expect("write confirmed gain");
        winner
    }
}

impl objective::Objective<'_> {
    pub(super) fn replay(
        &mut self,
        dir: &Path,
        bank: &mut Batch<'_>,
        policies: &[Joint; 4],
        fit: Fit,
    ) {
        let all = (0..bank.cases.len()).collect::<Vec<_>>();
        let window = Window {
            policies,
            inputs: &all,
            fit,
        };
        save(dir, "candidate.json", &policies[3]);
        let (final_gain, replay) = window.compare(bank, Stage::Replay);
        let times: Vec<_> = replay.iter().map(|t| [t[0], t[3]]).collect();
        let (gain, bound) = self.score(&times);
        let publish = gain > bound;
        eprintln!(
            "whole-corpus replay gain {gain} bound {bound}, publishing {}",
            if publish { "candidate" } else { "seed" }
        );
        save(
            dir,
            "publication.json",
            &json!({"times_fs_x2":times,"gain_q16":gain,"bound":bound,"candidate":publish}),
        );

        eprintln!("training replay on {} scenes {final_gain:?}", all.len());
        bank.out.sync_all().expect("flush contrasts");
        save(dir, "joint.json", &policies[if publish { 3 } else { 0 }]);
    }
}
