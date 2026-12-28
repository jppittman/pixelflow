//! Replay a prefix inside production saturation. Only priorities change.
//! Each branch keeps the same policy after the one nominated action.
use super::super::paths::{self, Clocks, Key, Mode, Pair};
use super::*;
use pixelflow_pipeline::jit_bench::lattice::Trial;
use std::num::NonZeroU64;
mod ordered;
use ordered::View;
mod cases;
mod check;
mod unlock;

pub(super) struct Run {
    pub cap: u64,
    pub model: SearchModel,
    pub audit: bool,
}

#[derive(Clone, Eq, PartialEq, Debug)]
struct Choice {
    target: RewriteTarget,
    key: Key,
    label: String,
    binding: String,
}

#[derive(Default)]
struct Trace {
    frontiers: BTreeMap<u64, Vec<Choice>>,
    committed: Vec<Choice>,
}

struct Branch {
    trace: Trace,
    result: Product,
}

#[derive(Clone)]
struct Control {
    view: View,
    cap: u64,
    cadence: NonZeroU64,
    policy: Option<Arc<paths::Head>>,
}

impl Control {
    fn new(cap: u64, cadence: u64) -> Self {
        assert!(cap > 0 && cadence <= cap);
        Self {
            cap,
            view: View::Immediate,
            cadence: NonZeroU64::new(cadence).expect("zero refresh interval"),
            policy: None,
        }
    }

    fn run(&self, src: &Source, prefix: &[Choice]) -> Branch {
        assert!(prefix.len() <= self.cap as usize);
        let trace = Arc::new(Mutex::new(Trace::default()));
        let proposals = Arc::clone(&trace);
        let commits = Arc::clone(&trace);
        let policy = self.policy.clone();
        let forced = prefix.to_vec();
        let cap = self.cap;
        let view = self.view;

        let model = platform_search_model()
            .clone()
            .with_refresh_interval(self.cadence)
            .with_edit_priority(move |edit| {
                let remaining = edit.remaining;
                let key = view.observe(&edit);
                let here = Choice {
                    target: edit.target,
                    key,
                    label: edit
                        .rules
                        .label_of(edit.target.rule_idx.get())
                        .expect("undeclared rule"),
                    binding: format!("{:?}", edit.action),
                };
                let rank = if let Some(want) = forced.get((cap - remaining) as usize) {
                    if *want == here {
                        0
                    } else {
                        1 + policy.as_ref().map_or(0, |p| p.priority(&here.key))
                    }
                } else {
                    policy.as_ref().map_or(0, |p| p.priority(&here.key))
                };
                let mut state = proposals.lock().expect("proposal audit");
                state.frontiers.entry(remaining).or_default().push(here);
                rank
            })
            .observe_edit_commits(move |target, n| {
                let mut state = commits.lock().expect("commit audit");
                assert_eq!(n as usize, state.committed.len() + 1);
                let remaining = *state
                    .frontiers
                    .first_key_value()
                    .expect("empty committed frontier")
                    .0;
                let choice = state.frontiers[&remaining]
                    .iter()
                    .find(|p| p.target == target)
                    .expect("committed target absent from its own frontier")
                    .clone();
                state.committed.push(choice);
            });
        let result = select_with(
            src,
            Arm::Stock,
            Some(&Run {
                cap,
                model,
                audit: true,
            }),
        );
        let trace = Arc::into_inner(trace)
            .expect("leaked observer")
            .into_inner()
            .expect("audit");
        assert!(
            trace.committed.starts_with(prefix),
            "requested intervention never committed"
        );
        assert_eq!(
            result.log["path"]
                .as_array()
                .expect("missing journal")
                .len(),
            trace.committed.len()
        );
        Branch { trace, result }
    }
}

impl Branch {
    fn record(&self) -> Value {
        let entry = |a: &Choice| json!({"site":format!("{:?}",a.target),"rule":a.label,"rhs":a.binding,"key":a.key});
        let offered=self.trace.frontiers.iter().map(|(remaining,choices)|
            json!({"remaining":remaining,"choices":choices.iter().map(entry).collect::<Vec<_>>()})).collect::<Vec<_>>();
        let committed = self.trace.committed.iter().map(entry).collect::<Vec<_>>();
        json!({"frontiers":offered,"committed":committed,"native":self.result.log})
    }
}

fn controls() -> Vec<Source> {
    let x = Kernel::x();
    let y = Kernel::y();
    let v = x.mul(&y).add(&x);
    let costly = v.sin().cos().sin().cos();
    let fast = v.add(&Kernel::constant(1.)).pow(&Kernel::constant(3.)).ln();
    [
        ("equal", costly.clone()),
        ("unequal", v.cos().sin().cos().sin()),
    ]
    .into_iter()
    .map(|(name, other)| Source::kernel(name.into(), costly.sub(&other).max(&fast)))
    .collect()
}

fn inspect(dir: &Path) {
    let mut out = File::create_new(dir.join("frontiers.jsonl")).expect("new frontiers");
    for src in controls() {
        for (cap, n) in [(1, 1), (2, 1), (2, 2)] {
            let control = Control::new(cap, n);
            let baseline = control.run(&src, &[]);
            let first = &baseline.trace.frontiers[&cap];
            assert!(first.len() > 1, "no competing matches for {}", src.name);
            for f in first {
                let branch = control.run(&src, std::slice::from_ref(f));
                assert_eq!(first, &branch.trace.frontiers[&cap], "fork drift");
                writeln!(
                    out,
                    "{}",
                    json!({"name":src.name,"cap":cap,"interval":n,"branch":branch.record()})
                )
                .unwrap();
            }
        }
    }
}

pub(super) fn run(mode: &str, dir: &Path) {
    match mode {
        "paths-mine" => unlock::mine(dir),
        "paths-delay" => unlock::challenge(dir),
        "paths-overfit" => unlock::overfit(dir),
        "paths-check" => check::replay(dir),
        "paths-select" => cases::select(dir),
        "paths-frontier" => unlock::frontier(dir),
        "paths-inspect" => inspect(dir),
        "paths-fit" => train(dir),
        "paths-corpus" => corpus(dir, Inventory::First),
        "paths-trajectory" => corpus(dir, Inventory::Trajectory),
        "paths-exposure" => corpus(dir, Inventory::Exposure),
        _ => panic!("unknown path experiment {mode}"),
    }
}

struct Credit {
    inventory: Inventory,
    clock: BenchSession,
    out: File,
    pairs: Vec<Pair>,
    seen: BTreeSet<String>,
}

impl Credit {
    /// A matched treatment changes the selected action immediately after
    /// prefix. Both branches resume under the identical continuation.
    fn forks(&mut self, src: &Source, control: &Control, prefix: &[Choice]) {
        let first = control.run(src, prefix);
        let at = prefix.len();
        let remaining = control.cap - (at as u64);
        let Some(chosen) = first.trace.committed.get(at) else {
            writeln!(
                self.out,
                "{}",
                json!({"name":src.name,"unavailable":remaining,"reason":first.result.log["stop"]})
            )
            .unwrap();
            return;
        };
        assert!(
            first.trace.frontiers.contains_key(&remaining) && chosen.key.remaining == remaining,
            "prefix must end at a refresh boundary"
        );
        let candidates = &first.trace.frontiers[&remaining];
        let mut seen = 0;
        // Bounded sampling in large scenes. Pick from the tail of the
        // current frontier so the forced move can cross the admission cut.
        let take = if control.cap == CAP {
            2
        } else {
            candidates.len()
        };
        let tail = candidates.iter().rev().filter(|a| *a != chosen);
        // Change the sampling distribution only. Keep the same number of
        // trials, and never use clocks or a held-out scene to select a fork.
        let contrast = if matches!(self.inventory, Inventory::Exposure) {
            let enabled = |c: &Choice| c.key.support.iter().any(|(path, _)| path[0] == 3);
            let baseline = enabled(chosen);
            tail.clone().find(|a| enabled(a) != baseline)
        } else {
            None
        };
        for other in contrast
            .into_iter()
            .chain(tail.filter(|a| Some(*a) != contrast))
            .take(take)
        {
            let mut next = prefix.to_vec();
            next.push(other.clone());
            let second = control.run(src, &next);
            // A batch can spend more than one application. Only actual
            // refresh boundaries have a new legal frontier and a new query.
            assert!(
                first
                    .trace
                    .frontiers
                    .range(remaining..)
                    .eq(second.trace.frontiers.range(remaining..)),
                "mismatched frontier along the common prefix"
            );
            let mut trajectories = [&first, &second].map(|branch| {
                branch
                    .trace
                    .committed
                    .iter()
                    .map(|c| c.target)
                    .collect::<Vec<_>>()
            });
            trajectories.sort_unstable();
            let context = format!(
                "{}:{}:{}:{:x}:{:?}:{}:{}:{at}:{trajectories:?}",
                study_version(),
                std::env::consts::ARCH,
                src.name,
                src.key(),
                SHAPE.extent(),
                control.cap,
                control.cadence
            );
            seen += 1;
            if !self.seen.insert(context.clone()) {
                continue;
            }
            let (clocks, samples) = self.clocks([&first.result, &second.result]);
            let pair = Pair {
                context,
                keys: [chosen.key.clone(), other.key.clone()],
                clocks,
            };
            writeln!(self.out,"{}",json!({"pair":pair,"index":at,"branches":[first.record(),second.record()],"samples":samples})).unwrap();
            self.pairs.push(pair);
        }
        if seen == 0 {
            writeln!(
                self.out,
                "{}",
                json!({"name":src.name,"reason":"sole eligible action","remaining":remaining})
            )
            .unwrap();
        }
    }

    fn clocks(&mut self, arms: [&Product; 2]) -> (Clocks, Value) {
        measured(&mut self.clock, arms, self.pairs.len())
    }
}

fn measured(clock: &mut BenchSession, arms: [&Product; 2], number: usize) -> (Clocks, Value) {
    // All arms here relink to the very same caller. A code replica
    // can cancel before sampling only with precisely the same slots.
    assert_eq!(
        arms[0].a.uniforms(),
        arms[1].a.uniforms(),
        "matched continuations changed caller slots"
    );
    if arms[0].image == arms[1].image {
        return (
            Clocks {
                same_image: true,
                windows: [[0; 2]; 2],
            },
            json!([]),
        );
    }
    let mut windows = [[0; 2]; 2];
    let mut samples = Vec::new();
    // select_with emits the selected term under FrameImages::new(None),
    // which resolves to the host platform model. Verify each timed image
    // against its own budgeted emission before either clock window runs.
    let images = arms.map(|p| p.image.as_slice());
    for (w, slot) in windows.iter_mut().enumerate() {
        let run = clock
            .interleave_checked(
                arms.map(|p| (&p.a, p.r, platform_search_model())),
                &images,
                Trial {
                    shape: SHAPE,
                    seed: 8001 + 2 * number as u64 + w as u64,
                    rounds: 31,
                },
            )
            .expect("matched terminal clock");
        assert_ne!(
            run.timings[1].identical_to, run.timings[0].identical_to,
            "distinct checked images reported as replicas"
        );
        for (arm, t) in run.timings.iter().enumerate() {
            let mut values = t.samples.iter().map(|x| ticks(x.get())).collect::<Vec<_>>();
            values.sort_unstable();
            assert_eq!(values.len(), 31);
            slot[arm] = values[15];
        }
        samples.push(joint_sweep::timings(&run));
    }
    (
        Clocks {
            same_image: false,
            windows,
        },
        Value::Array(samples),
    )
}

fn train(dir: &Path) {
    let mut credit = Credit {
        inventory: Inventory::First,
        clock: crate::joint::calibrated(),
        out: File::create_new(dir.join("pairs.jsonl")).expect("new fork log"),
        pairs: Vec::new(),
        seen: BTreeSet::new(),
    };
    let mut two = Control::new(2, 1);
    let cases = controls();
    for src in &cases {
        let root = two.run(src, &[]);
        for first in &root.trace.frontiers[&2] {
            credit.forks(src, &two, std::slice::from_ref(first));
        }
    }
    assert!(!credit.pairs.is_empty(), "no continuation forks");
    let tail = paths::fit(&credit.pairs, Mode::Future);
    tail.save(&dir.join("continuation.json"));
    two.policy = Some(Arc::new(tail));
    for src in &cases {
        credit.forks(src, &Control::new(1, 1), &[]);
        credit.forks(src, &two, &[]);
    }
    // A comparison against the scan-order seed cannot distinguish other
    // tied top scores. Revisit the incumbent in the same legal context.
    // Score both ablations against exactly the same sampled branches.
    for _ in 0..3 {
        let n = credit.pairs.len();
        let learned = Arc::new(paths::fit(&credit.pairs, Mode::Future));
        for src in &cases {
            for cap in [1, 2] {
                let mut control = Control::new(cap, 1);
                control.policy = Some(learned.clone());
                credit.forks(src, &control, &[]);
                if cap == 2 {
                    let replay = control.run(src, &[]);
                    credit.forks(src, &control, &replay.trace.committed[..1]);
                }
            }
        }
        if credit.pairs.len() == n {
            break;
        }
    }
    let mut receipt = File::create_new(dir.join("learned.jsonl")).expect("new control log");
    for (name, mode) in [("current", Mode::Current), ("future", Mode::Future)] {
        let head = paths::fit(&credit.pairs, mode);
        let file = dir.join(format!("{name}.json"));
        head.save(&file);
        let frozen = Arc::new(paths::Head::load(&file));
        assert_eq!(*frozen, head);
        eprintln!("PATH_FIT {name} {:?}", head.evidence);
        for src in &cases {
            for (cap, cadence) in [(1, 1), (2, 1), (2, 2)] {
                let mut control = Control::new(cap, cadence);
                let neutral = control.run(src, &[]);
                control.policy = Some(frozen.clone());
                let learned = control.run(src, &[]);
                let (clocks, samples) = credit.clocks([&neutral.result, &learned.result]);
                writeln!(receipt,"{}",json!({"mode":name,"name":src.name,"cap":cap,"cadence":cadence,"neutral":neutral.record(),"learned":learned.record(),"clocks":clocks,"samples":samples})).unwrap();
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Inventory {
    First,
    Trajectory,
    Exposure,
}

fn corpus(dir: &Path, inventory: Inventory) {
    let mut credit = Credit {
        inventory,
        clock: crate::joint::calibrated(),
        out: File::create_new(dir.join("corpus.jsonl")).expect("new fork log"),
        pairs: vec![],
        seen: BTreeSet::new(),
    };
    let inputs = joint_sweep::training();
    let held = flat::fixtures::evaluation()
        .into_iter()
        .map(|(name, _, k)| Source::kernel(name.into(), k).key())
        .collect::<BTreeSet<_>>();
    assert!(
        inputs.iter().all(|src| !held.contains(&src.key())),
        "held-out overlap"
    );
    let control = Control::new(CAP, 192);
    for src in &inputs {
        eprintln!("PATH_TRAIN {}", src.name);
        credit.forks(src, &control, &[]);
        if !matches!(inventory, Inventory::First) {
            // Each snapshot has one budget query. Reproduce the neutral
            // path to every later snapshot, then intervene once there.
            let seed = control.run(src, &[]);
            for &remaining in seed.trace.frontiers.keys().rev() {
                if remaining == control.cap {
                    continue;
                }
                let at = usize::try_from(control.cap - remaining).expect("prefix exceeds usize");
                credit.forks(src, &control, &seed.trace.committed[..at]);
            }
        }
    }
    assert!(!credit.pairs.is_empty(), "empty training set");
    for (name, mode) in [("current", Mode::Current), ("future", Mode::Future)] {
        let head = paths::fit(&credit.pairs, mode);
        head.save(&dir.join(format!("{name}.json")));
    }
}
