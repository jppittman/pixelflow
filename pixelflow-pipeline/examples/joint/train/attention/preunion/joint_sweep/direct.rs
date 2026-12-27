//! Sparse GF(2) decisions over the structures available at each decision.
//! Only training proposes paths. Execution probes the fitted addresses
//! directly on the live edit, graph or selected term.
use super::*;
use pixelflow_codegen::dag_attention::local::{Gate, Key};
use pixelflow_ir::Lit;
use view::View;
mod fit;
mod ranking;
pub(in crate::joint::train::attention) mod rows;
mod term;
mod view;

fn lit(l: Lit) -> u64 {
    let role = match l {
        Lit::Real(_) => 1u64,
        Lit::Int(_) => 2,
        Lit::Mask(_) => 3,
    };
    (role << 32) | u64::from(l.bits())
}
fn op(o: OpKind) -> u64 {
    0x100 + u64::from(o.marshal().to_bytes()[0])
}

pub(super) struct Sample {
    pub name: String,
    pub keys: [Vec<Key>; 3],
    pub prior: bool,
    pub cost: [i64; 4],
}

pub(in crate::joint::train::attention::preunion) use ranking::Rank;
type Paths = BTreeSet<Vec<u16>>;
fn present(paths: &Paths, read: impl Fn(&[u16]) -> Option<u64>) -> Vec<Key> {
    paths
        .iter()
        .filter_map(|p| {
            read(p).map(|token| Key {
                path: p.clone(),
                token,
            })
        })
        .collect()
}
pub(in crate::joint::train::attention::preunion) fn run(mode: &str, dir: &Path) {
    match mode {
        m if m.starts_with("rows-") => rows::run(m, dir),
        "direct-fit" => train(dir, Weighting::Raw),
        "direct-fit-balanced" => train(dir, Weighting::PerKernel),
        "direct-trace" => trace(dir),
        "direct-ablation" => comparison::ablation(dir),
        "direct-compare" => comparison::run_direct(dir),
        "direct-single" => single_with(dir, Experiment::direct(dir), Scope::Unrestricted),
        "direct-factored-single" => single_with(dir, Experiment::direct(dir), Scope::Zero64),
        "direct-collect" => collect_under(dir, Arm::Direct(Rank::load(dir))),
        "direct-index" | "direct-replay" => ranking::replay(dir, mode),
        "direct-rank" => ranking::train(dir, Weighting::Raw),
        "direct-rank-balanced" => ranking::train(dir, Weighting::PerKernel),
        _ => panic!("bad direct mode {mode}"),
    }
}

pub(super) struct Heads([Gate; 2]);

impl Heads {
    pub(super) fn price(&self, graph: &Graph) -> bool {
        let view = View::graph(graph);
        self.0[0].selects(&|p| view.read(p))
    }
    pub(super) fn sweep(&self, selected: &Term) -> bool {
        self.0[1].selects(&|p| term::read(selected.a.term(selected.r), p))
    }
}

impl Experiment {
    pub(super) fn direct(dir: &Path) -> Self {
        let frozen: Frozen =
            serde_json::from_str(&read_to_string(dir.join("gates.json")).unwrap()).unwrap();
        assert_eq!(frozen.format, format_version());
        assert_eq!(frozen.vocabulary, vocabulary());
        let gates = frozen.gates;
        for (gate, scope) in gates.iter().zip(["price", "sweep"]) {
            assert_eq!(gate.scope, scope);
            assert_eq!(gate.row, "columns");
            assert!(gate.keys.is_sorted() && gate.keys.windows(2).all(|w| w[0] != w[1]));
        }
        Self {
            dictionary: None,
            rank: Arm::Direct(Rank::load(dir)),
            fixed: Arm::Stock,
            models: BTreeMap::new(),
            direct: Some(Heads(gates)),
        }
    }
}

fn train(dir: &Path, weighting: Weighting) {
    let rows = values(&dir.join("corners.jsonl"));
    let n = read_to_string(dir.join("corners.complete"))
        .unwrap()
        .trim()
        .parse::<usize>()
        .unwrap();
    assert_eq!(n, rows.len());
    let arm = Arm::Direct(Rank::load(dir));
    let mut inputs = training();
    let mut seen = BTreeSet::new();
    inputs.retain(|s| seen.insert(s.key()));
    assert_eq!(n, inputs.len());
    let mut proposals = Paths::new();
    let mut totals = BTreeMap::new();
    let mut corpus = Vec::new();
    for (src, v) in inputs.iter().zip(rows) {
        assert_eq!(v["version"], study_version());
        assert_eq!(v["key"], src.key());
        assert_eq!(v["source"], src.name);
        assert_eq!(v.get("q"), Some(&Value::Null), "legacy label");
        let mut g = Graph::new(src, &arm, Instant::now(), None, Scope::Unrestricted);
        assert_eq!(v["apps"], g.stats.applications);
        let terms =
            [false, true].map(|price| g.extract(src, Some(price), &platform_search_model().costs));
        assert_eq!(v["terms"], json!(terms.each_ref().map(Term::key)));
        assert_eq!(v["costs"], json!(terms.each_ref().map(|t| t.dag)));
        proposals.extend(View::graph(&g).paths());
        for t in &terms {
            proposals.extend(term::paths(t.a.term(t.r)));
        }
        let blocks = v["blocks"].as_array().unwrap();
        assert_eq!(blocks.len(), 2);
        let loss = regret(blocks);
        let family = src.name.rsplit_once('/').unwrap().0;
        let total = totals.entry(family).or_insert(0i64);
        *total = loss
            .iter()
            .copied()
            .try_fold(*total, i64::checked_add)
            .expect("family loss overflow");
        corpus.push((g, terms, loss));
    }
    eprintln!(
        "{} distinct paths across {n} training graphs",
        proposals.len()
    );
    let mut samples = Vec::new();
    for (src, (g, [r, c], loss)) in inputs.iter().zip(&corpus) {
        let view = View::graph(g);
        let price = present(&proposals, |p| view.read(p));
        let [sr, sc] = [r, c].map(|t| present(&proposals, |p| term::read(t.a.term(t.r), p)));
        let mass = totals[src.name.rsplit_once('/').unwrap().0];
        samples.push(Sample {
            name: src.name.clone(),
            keys: [price, sr, sc],
            prior: prior(src),
            cost: loss.map(|v| weighting.weight(v, mass)),
        });
    }
    let fitted = Heads(fit::train(&samples, dir));
    let mut checks = Vec::new();
    for (s, (g, terms, loss)) in samples.iter().zip(&corpus) {
        let probes = [
            fitted.price(g),
            fitted.sweep(&terms[0]),
            fitted.sweep(&terms[1]),
        ];
        for (j, &actual) in probes.iter().enumerate() {
            let gate = &fitted.0[j.min(1)];
            let recorded = gate
                .keys
                .iter()
                .fold(gate.bias, |a, k| a ^ s.keys[j].contains(k));
            assert_eq!(actual, recorded, "training probe drift {} {j}", s.name);
        }
        let price = usize::from(probes[0] ^ s.prior);
        let choice = price + 2 * usize::from(probes[1 + price] ^ s.prior);
        checks.push(json!({"source":s.name,"prior":s.prior,"responses":probes,"choice":choice,"cost":s.cost,"ppm":loss,"reads":s.keys.each_ref().map(Vec::len)}));
    }
    save(dir, "direct-labels.json", &checks);
    save(
        dir,
        "gates.json",
        &Frozen {
            format: format_version(),
            vocabulary: vocabulary(),
            gates: fitted.0,
        },
    );
}

// A replay that changes one input to ranking, keeping every rule's bias.
// Full uses the last positive training step, independent of validation.
pub(super) fn ablate(dir: &Path, name: &str) -> Experiment {
    let mut ex = Experiment::direct(dir);
    if name == "bias" {
        let Arm::Direct(rank) = &mut ex.rank else {
            unreachable!()
        };
        Arc::get_mut(rank).unwrap().biases();
    } else if name == "full" {
        let fit: Value =
            serde_json::from_str(&read_to_string(dir.join("direct-fit.json")).unwrap()).unwrap();
        let last = fit["steps"].as_array().unwrap().last().unwrap();
        ex.direct = Some(Heads(
            serde_json::from_value(last["gates"].clone()).unwrap(),
        ));
    } else {
        assert!(matches!(name, "prior" | "joint"));
    }
    ex
}

fn trace(dir: &Path) {
    let _clock = crate::joint::calibrated();
    let mut evidence = Vec::new();
    for (name, _, kernel) in flat::fixtures::evaluation() {
        let src = Source::kernel(name.into(), kernel);
        for family in ["raw", "balanced"] {
            let mut ex = Experiment::direct(&dir.join(family));
            let Arm::Direct(rank) = &mut ex.rank else {
                unreachable!()
            };
            let counts = Arc::get_mut(rank).unwrap().trace();
            let entry = ex.compile(&src, "joint");
            let target = dir.join(format!("images/{name}.{family}.joint.bin"));
            assert!(
                entry.image == std::fs::read(target).unwrap(),
                "audit image changed {name}"
            );
            evidence.push(json!({"source":name,"family":family,"compile":entry.log,"counts":*counts.lock().unwrap()}));
        }
    }
    save(dir, "trace.json", &evidence);
}

fn vocabulary() -> Vec<String> {
    OpKind::all()
        .map(|o| format!("{}={}", op(o), o.variant_name()))
        .collect()
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Frozen {
    format: String,
    vocabulary: Vec<String>,
    gates: [Gate; 2],
}
fn format_version() -> String {
    format!("{}/member-port-v1", study_version())
}
