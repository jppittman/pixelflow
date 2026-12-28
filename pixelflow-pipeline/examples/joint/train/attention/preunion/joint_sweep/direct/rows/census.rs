//! Structural visits are collected separately from timing. Each probe
//! follows actual ordered operand ports. A missing address has no token.
use super::*;
#[derive(Default, Serialize, Deserialize)]
pub(super) struct Visit {
    pub counts: BTreeMap<String, usize>,
    pub changed: BTreeMap<String, usize>,
}
pub(super) fn observe(model: SearchModel, data: Arc<Mutex<Visit>>) -> SearchModel {
    let base = platform_search_model().coefficients();
    model.observe(move |o| {
        let r = o.site.row();
        let mut v = data.lock().expect("row trace");
        *v.counts.entry(r.into()).or_default() += 1;
        assert_eq!(o.weights.len(), o.columns.len());
        if o.columns
            .iter()
            .zip(o.weights)
            .any(|(&c, w)| base[&(r, c)] != *w)
        {
            *v.changed.entry(r.into()).or_default() += 1;
        }
    })
}
#[derive(Default)]
struct Keys {
    count: usize,
    paths: BTreeMap<Key, usize>,
}
// Use the same sample clock for discovery and for the support of NOT key.
// A missing port at a sampled site is a negative observation.
const DENSE_PREFIX: usize = 16;
pub(super) fn samples(calls: usize) -> usize {
    let tail = calls.max(DENSE_PREFIX).ilog2() - DENSE_PREFIX.ilog2();
    calls.min(DENSE_PREFIX) + tail as usize
}
impl Keys {
    fn record(&mut self, q: &Probe<'_>) {
        self.count += 1;
        // Bound training diagnostics on hot paths, independently of the live
        // policy. Fit from the first sites and geometrically spaced later ones.
        if self.count > DENSE_PREFIX && !self.count.is_power_of_two() {
            return;
        }
        let mut pending = vec![Vec::new()];
        while let Some(path) = pending.pop() {
            let Some(token) = q(&path) else { continue };
            if path.len() < 3 {
                for port in 0..4 {
                    let mut child = path.clone();
                    child.push(port);
                    pending.push(child);
                }
            }
            *self.paths.entry(Key { path, token }).or_default() += 1;
        }
    }
}
#[derive(Serialize, Deserialize)]
pub(super) struct Case {
    pub name: String,
    pub index: usize,
    pub auxiliary: bool,
    pub compiler_path: String,
    pub visits: Visit,
    pub keys: BTreeMap<String, Vec<(Key, usize)>>,
    pub calls: BTreeMap<String, usize>,
}
pub(super) fn extra() -> Corpus {
    Corpus::new(
        DecisionSchema::current(),
        Suites {
            probes: true,
            packed: true,
        },
    )
}
pub(super) fn at(mut p: Local, prior: &SearchModel) -> Local {
    if std::ptr::eq(
        prior,
        pixelflow_codegen::dag_attention::learned_frame_prior(),
    ) {
        p.template = p.template.with_frame_prior();
    } else {
        assert!(std::ptr::eq(prior, platform_search_model()));
    }
    p
}
fn profile(case: (usize, &str), input: (&Local, &str), call: impl FnOnce(&SearchModel)) -> Case {
    let (i, name) = case;
    let (local, compiler_path) = input;
    let mut by_scope = BTreeMap::<String, Keys>::new();
    let history = Arc::new(Mutex::new(Visit::default()));
    let bank = Arc::new(Mutex::new(BTreeMap::<String, Keys>::new()));
    let sink = bank.clone();
    let model = observe(
        local.model().with_fixed_focus(move |scope, query| {
            sink.lock()
                .expect("subgraph trace")
                .entry(scope.into())
                .or_default()
                .record(query);
            vec![]
        }),
        history.clone(),
    );
    call(&model);
    drop(model);
    std::mem::swap(&mut *bank.lock().unwrap(), &mut by_scope);
    let calls = by_scope.iter().map(|(s, k)| (s.clone(), k.count)).collect();
    let keys = by_scope
        .into_iter()
        .map(|(s, k)| (s, k.paths.into_iter().collect()))
        .collect();
    let visits = std::mem::take(&mut *history.lock().unwrap());
    Case {
        name: name.into(),
        index: i,
        auxiliary: compiler_path == "auxiliary",
        compiler_path: compiler_path.into(),
        visits,
        keys,
        calls,
    }
}
// The ranker changes which members can be observed in a bounded search.
// Never fit a platform-order policy on a ranked census or vice versa.
pub(super) const RANKED: &str = "cpu-scene";
pub(super) const PLATFORM: &str = "cpu-scene-platform";

pub(super) enum TrainingSet {
    Platform,
    Cpu,
    Mixed,
}
pub(super) fn inventory(dir: &Path, corpus: TrainingSet) {
    let root = blank();
    let rank = match corpus {
        TrainingSet::Platform => None,
        TrainingSet::Cpu | TrainingSet::Mixed => Some(Rank::load(dir)),
    };
    let job = Job {
        rank: rank.as_ref(),
    };
    let held = evaluation()
        .iter()
        .map(Source::key)
        .collect::<BTreeSet<_>>();
    let mut known = BTreeSet::new();
    let mut out = File::create_new(dir.join("index.jsonl")).expect("fresh census directory");
    let mut total = 0;
    for (i, s) in training().iter().enumerate() {
        assert!(
            !held.contains(&s.key()) && known.insert(s.key()),
            "training overlap {}",
            s.name
        );
        let scene = if job.rank.is_some() { RANKED } else { PLATFORM };
        let record = profile((i, &s.name), (&root, scene), |m| {
            job.build(s, m);
        });
        writeln!(out, "{}", serde_json::to_string(&record).unwrap()).unwrap();
        total += 1;
    }
    // Keep component microbenchmarks out of the end-to-end CPU fit.
    if !matches!(corpus, TrainingSet::Mixed) {
        eprintln!("training on {total} complete CPU scenes");
        save(dir, "index.complete", &total);
        return;
    }
    let mut more = extra();
    for i in 0..more.len() {
        let name = more.name(i).to_owned();
        // The primary set already covers the flat suite, including variants.
        if !name.contains('/') || held_out(&name) {
            continue;
        }
        eprintln!("inventory {name}");
        let p = at(root.clone(), more.prior(i));
        let record = profile((i, &name), (&p, "auxiliary"), |m| {
            let pair = more.pair(i, [m, m], 1831, 8);
            assert!(pair.identical, "control replica changed on {name}");
        });
        writeln!(out, "{}", serde_json::to_string(&record).unwrap()).unwrap();
        total += 1;
    }
    save(dir, "index.complete", &total);
}
