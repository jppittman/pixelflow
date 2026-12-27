//! The ordinary CPU scene compiler, one unmodified target vector and fixed
//! allowance. No training updates while reading the twelve held-out shaders.
use super::*;
use crate::joint::train::attention::paths::{self, Clocks, Head, Key as BoundKey, Mode};
use std::sync::atomic::{AtomicUsize, Ordering};

struct Condition {
    name: &'static str,
    policy: SearchModel,
    visits: Arc<AtomicUsize>,
    votes: Arc<AtomicUsize>,
}
impl Condition {
    fn new(name: &'static str, policy: SearchModel) -> Self {
        Self {
            name,
            policy,
            visits: Arc::default(),
            votes: Arc::default(),
        }
    }
    fn head(name: &'static str, head: Arc<Head>) -> Self {
        let mut cond = Self::new(name, baseline());
        let seen = cond.visits.clone();
        let votes = cond.votes.clone();
        cond.policy = cond
            .policy
            .with_refresh_interval(192.try_into().unwrap())
            .with_edit_priority(move |edit| {
                let key = BoundKey::observe(&edit);
                let rank = head.priority(&key);
                seen.fetch_add(1, Ordering::Relaxed);
                let priority = if name == "neutral" {
                    std::hint::black_box(rank);
                    0
                } else {
                    rank
                };
                votes.fetch_add(usize::from(priority == 0), Ordering::Relaxed);
                priority
            });
        cond
    }
    fn compile(&self, src: &Source) -> Program {
        self.visits.store(0, Ordering::Relaxed);
        self.votes.store(0, Ordering::Relaxed);
        let mut p = Job { rank: None }.compile(src, &self.policy);
        p.log["ranked"] = json!(self.visits.load(Ordering::Relaxed));
        // All neutral proposals tie at zero, regardless of the shadow rank.
        p.log["zero_priority"] = json!(self.votes.load(Ordering::Relaxed));
        p
    }
}

fn baseline() -> SearchModel {
    let mut stock = platform_search_model().clone();
    stock.exploration.applications = pixelflow_search::egraph::decision::allowance::Weights {
        fixed: CAP.try_into().unwrap(),
        classes: 0,
        minted: 0,
    };
    stock
}

fn heads(dir: &Path) -> [Condition; 3] {
    let current = Arc::new(Head::load(&dir.join("current.json")));
    let future = Arc::new(Head::load(&dir.join("future.json")));
    assert_eq!((current.mode, future.mode), (Mode::Current, Mode::Future));
    [
        Condition::head("neutral", future.clone()),
        Condition::head("current", current),
        Condition::head("future", future),
    ]
}

fn samples<const N: usize>(p: &mut [Program; N], offset: usize) -> [Vec<u64>; N] {
    let mut times: [Vec<u64>; N] = std::array::from_fn(|_| Vec::new());
    for r in 0..40 {
        for k in 0..N {
            let i = (offset + r + k) % N;
            let ns = ticks(p[i].sample());
            if r >= 8 {
                times[i].push(ns);
            }
        }
    }
    times
}

#[derive(Clone, Copy)]
enum RankedPrograms {
    Shared,
    Distinct,
}

fn window(samples: &[Vec<u64>; 3], programs: RankedPrograms) -> [u64; 3] {
    let median = |mut times: Vec<u64>| {
        assert!(!times.is_empty(), "empty confirmation window");
        times.sort_unstable();
        times[times.len() / 2]
    };
    if matches!(programs, RankedPrograms::Shared) {
        let pooled = median([samples[1].as_slice(), samples[2].as_slice()].concat());
        [median(samples[0].clone()), pooled, pooled]
    } else {
        samples.each_ref().map(|arm| median(arm.clone()))
    }
}

#[test]
fn a_shared_archive_has_one_execution_contribution_per_window() {
    let raw = [vec![10, 11], vec![1, 2], vec![6, 7]];
    assert_eq!(window(&raw, RankedPrograms::Distinct), [11, 2, 7]);
    assert_eq!(window(&raw, RankedPrograms::Shared), [11, 6, 6]);
}

pub(super) fn confirm(dir: &Path) {
    let arms = heads(dir);
    let mut out = File::create_new(dir.join("confirmation.jsonl")).expect("new confirmation");
    let inputs = training();
    let mut clocks: [Vec<Clocks>; 2] = std::array::from_fn(|_| Vec::new());
    let mut misses = [0; 3];
    for (idx, src) in inputs.iter().enumerate() {
        let mut p = arms.each_ref().map(|a| a.compile(src));
        let logs = p.each_ref().map(|program| program.log.clone());
        for i in 0..3 {
            misses[i] += usize::from(logs[i]["over_budget"] == true);
        }
        let raw = [samples(&mut p, idx), samples(&mut p, idx + 1)];
        // Identical implementations answer the same execution question.
        // Keep their compilation receipts separate. Pool only within the
        // same window, on identical complete archives and frame outputs.
        let replicas = p[1].same(&p[2]);
        let programs = if replicas {
            RankedPrograms::Shared
        } else {
            RankedPrograms::Distinct
        };
        let windows = raw.each_ref().map(|samples| window(samples, programs));
        let mut same = [false; 2];
        for i in 1..3 {
            same[i - 1] = p[0].same(&p[i]);
            clocks[i - 1].push(Clocks {
                same_image: same[i - 1],
                windows: windows.map(|w| [w[0], w[i]]),
            });
        }
        writeln!(
            out,
            "{}",
            json!({"source":src.name,"compile":logs,"same":same,"ranked_replicas":replicas,"samples":raw})
        )
        .unwrap();
    }
    assert!(!inputs.is_empty());
    let approved = clocks.each_ref().map(|x| paths::confirm(x));
    let eligible =
        std::array::from_fn::<_, 2, _>(|i| approved[i] && misses[0] == 0 && misses[i + 1] == 0);
    let receipt = json!({"inputs":inputs.len(),"arms":arms.each_ref().map(|a|a.name),"misses":misses,"beats_neutral":approved,"eligible":eligible});
    eprintln!("PATH_CONFIRM {receipt}");
    serde_json::to_writer(
        File::create_new(dir.join("approval.json")).unwrap(),
        &receipt,
    )
    .unwrap();
}

pub(super) fn compare(dir: &Path) {
    let [neutral, current, future] = heads(dir);
    let frozen = Rank::load(dir);
    let mut frozen_arm = Condition::new("frozen", baseline());
    let seen = frozen_arm.visits.clone();
    let votes = frozen_arm.votes.clone();
    frozen_arm.policy = frozen_arm
        .policy
        .with_refresh_interval(192.try_into().unwrap())
        .with_edit_priority(move |edit| {
            seen.fetch_add(1, Ordering::Relaxed);
            let Disposition::Rank(rank) = frozen.order(edit) else {
                panic!("frozen rank suppressed a proposal")
            };
            votes.fetch_add(usize::from(rank == 0), Ordering::Relaxed);
            rank
        });
    let arms = [
        Condition::new("platform", baseline()),
        neutral,
        current,
        future,
        frozen_arm,
        Condition::new("static", load_joint(dir, "static").static_model()),
        Condition::new("local", load_joint(dir, "attention").model()),
    ];
    let mut out = File::create_new(dir.join("held.jsonl")).expect("new held-out run");
    let held = evaluation();
    let train = training().iter().map(Source::key).collect::<BTreeSet<_>>();
    let images = dir.join("images");
    create_dir(&images).expect("new image directory");
    for a in &arms {
        a.compile(&held[0]);
    }
    for block in 0..arms.len() {
        for j in 0..held.len() {
            let idx = (j + block * 5) % held.len();
            let src = &held[idx];
            assert!(!train.contains(&src.key()), "training overlap {}", src.name);
            let offset = (idx + block) % arms.len();
            let mut p: [Program; 7] =
                std::array::from_fn(|i| arms[(i + offset) % arms.len()].compile(src));
            p.rotate_right(offset);
            let raw = samples(&mut p, offset);
            for (i, a) in arms.iter().enumerate() {
                let path = images.join(format!("{}.{}.bin", src.name, a.name));
                if block == 0 {
                    File::create_new(&path)
                        .unwrap()
                        .write_all(&p[i].image)
                        .unwrap();
                } else {
                    assert!(
                        p[i].image == std::fs::read(&path).unwrap(),
                        "unstable archive {} {}",
                        src.name,
                        a.name
                    );
                }
                writeln!(out,"{}", json!({"source":src.name,"key":src.key(),"arm":a.name,"block":block,"offset":offset,"compile":p[i].log,"same_as_platform":p[0].same(&p[i]),"same_as_neutral":p[1].same(&p[i]),"changed":p[0].changed(&p[i]),"samples":raw[i]})).unwrap();
            }
        }
    }
}
