//! Direct, site-local GF(2) decisions. Only the numeric prices of feasible
//! alternatives may change. Preserve the application's search envelope.
use super::*;
use crate::joint::{Corpus, Suites};
use pixelflow_codegen::dag_attention::{Policy, local::Local};
use pixelflow_search::egraph::decision::{budget, focus::Probe};
use std::collections::BTreeMap;
mod census;
pub(in crate::joint::train::attention) mod learn;
mod paths;

fn blank() -> Local {
    let stock = platform_search_model().coefficients();
    let rows = stock.keys().map(|k| k.0).collect::<BTreeSet<_>>();
    let free: Vec<_> = rows.into_iter().filter(|r| !budget(r)).collect();
    let mut rng = Rng(763019);
    let alt = proposal(&stock, &free, &mut rng);
    let template = Policy::new(&stock, &alt);
    assert!(template.fixed_caps);
    for row in template.columns.keys() {
        assert_eq!(
            Local::scopes(row).is_empty(),
            budget(row),
            "unregistered {row}"
        );
    }
    Local {
        local_revision: 1,
        applications: u32::try_from(CAP)
            .unwrap()
            .try_into()
            .expect("application count overflow"),
        template,
        gates: vec![],
    }
}
use pixelflow_core::{
    Lattice,
    lattice::{PIXEL_CENTER, manifold::archive::Archive},
};
use pixelflow_graphics::{
    PlatformPixel,
    render::{
        Frame,
        scene::{CpuScene, SceneProgram},
    },
};

struct Job<'a> {
    rank: Option<&'a Arc<Rank>>,
}

struct Program {
    scene: CpuScene<0>,
    frame: Frame<PlatformPixel>,
    image: Vec<u8>,
    log: Value,
}

impl Program {
    fn same(&self, rhs: &Self) -> bool {
        self.image == rhs.image && self.changed(rhs) == 0
    }
    fn sample(&mut self) -> f64 {
        let t = Instant::now();
        self.scene.bind([]).render(&mut self.frame, 1);
        std::hint::black_box(&self.frame.data);
        let ns = t.elapsed().as_nanos();
        assert!(ns > 0, "empty scene clock");
        ns as f64 / self.frame.data.len() as f64
    }

    fn changed(&self, rhs: &Self) -> usize {
        assert_eq!(self.frame.data.len(), rhs.frame.data.len());
        self.frame
            .data
            .iter()
            .zip(&rhs.frame.data)
            .filter(|(a, b)| a.0 != b.0)
            .count()
    }
}

impl Job<'_> {
    // Observation requires the full decision stream, so it runs separately
    // from the immutable member program used for deployment and timing.
    fn verify_coverage(
        &self,
        src: &Source,
        model: &SearchModel,
        deployed: &Program,
        sink: Arc<Mutex<census::Visit>>,
    ) {
        let (replay, _) = self.build(src, &census::observe(model.clone(), sink));
        assert!(
            deployed.image == replay.image,
            "instrumentation changed the scene archive for {}",
            src.name
        );
        assert_eq!(
            deployed.changed(&replay),
            0,
            "inconsistent scene replay for {}",
            src.name
        );
    }

    fn compile(&self, src: &Source, policy: &SearchModel) -> Program {
        let (program, elapsed) = self.build(src, policy);
        // Report every deployment miss without censoring slow shaders.
        // Coverage replay has its own overhead and no wall target.
        if elapsed > WALL {
            eprintln!("{} missed compile limit {WALL:?} ({elapsed:?})", src.name);
        }
        program
    }

    fn build(&self, src: &Source, policy: &SearchModel) -> (Program, Duration) {
        let start = Instant::now();
        let mut model = policy.clone();
        let ranked = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        if let Some(rank) = self.rank {
            let rank = Arc::clone(rank);
            let seen = Arc::clone(&ranked);
            model = model.with_edit_priority(move |edit| {
                seen.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Disposition::Rank(score) = rank.order(edit) else {
                    panic!("scorer suppressed a legal edit")
                };
                score
            });
        }
        let limits = model.exploration.applications;
        assert_eq!(
            (u64::from(limits.fixed), limits.classes, limits.minted),
            (CAP, 0, 0)
        );
        // The authored 64x64 suite samples integer indices. A pixel band
        // supplies centers, so translate exactly once at the input boundary.
        let mut a = ExprArena::new();
        let r = a.splice_term(src.a.term(src.r));
        let delta = Kernel::constant(PIXEL_CENTER);
        let input = Kernel::from_parts(a, r).at(Kernel::x().sub(&delta), Kernel::y().sub(&delta));
        let shape = SHAPE.extent();
        let scene = CpuScene::compile_plane_with_search(&Lattice::new(shape), &input, &model)
            .unwrap_or_else(|e| panic!("{}: {e}", src.name));
        let elapsed = start.elapsed();
        // Account for layouts, producer code, captures and the residual. A
        // shared band image alone cannot identify an execution plan.
        let mut archive = Archive::default();
        let layout = scene.archive(&mut archive);
        let (tables, code) = archive.finish();
        // A closed strip is a complete execution plan with no text.
        assert!(
            !layout.is_empty() && (!code.is_empty() || tables.len() > 8),
            "missing executable plan for {}",
            src.name
        );
        let bytes: usize = code.iter().map(Vec::len).sum();
        let mut image = Vec::new();
        for part in [&layout, &tables].into_iter().chain(&code) {
            image.extend_from_slice(&(part.len() as u64).to_le_bytes());
            image.extend_from_slice(part);
        }
        let log = json!({"key":src.key(),"ns":elapsed.as_nanos(),"cap_per_search":CAP,"wall_ns":WALL.as_nanos(),"over_budget":elapsed>WALL,"bytes":bytes,
            "ranked":ranked.load(std::sync::atomic::Ordering::Relaxed),"sections":code.len(),"layout_bytes":layout.len(),"table_bytes":tables.len(),"path":"cpu-scene"});
        let mut p = Program {
            scene,
            frame: Frame::new(shape[0], shape[1]),
            image,
            log,
        };
        let first = ticks(p.sample());
        p.log["first_fs_pixel"] = json!(first);
        (p, elapsed)
    }
}

fn evaluation() -> Vec<Source> {
    let inputs = flat::fixtures::evaluation()
        .into_iter()
        .map(|(n, _, k)| Source::kernel(n.to_string(), k))
        .collect::<Vec<_>>();
    assert_eq!(inputs.len(), 12);
    inputs
}
fn load(d: &Path, name: &str) -> Local {
    let p: Local = serde_json::from_str(&read_to_string(d.join(name)).unwrap()).unwrap();
    assert_eq!(u64::from(p.applications.get()), CAP);
    p
}
fn mode(d: &Path, label: &str) -> Local {
    match label {
        "rows-platform" | "rows-base" => blank(),
        "rows-static" => load(d, "rows-static.json"),
        "rows" => load(d, "rows.json"),
        "rows-factored" => panic!("origin-zero proofs require a verified frame domain"),
        _ => panic!("bad policy {label}"),
    }
}
const PRICED: &[&str] = &[
    "priced-platform",
    "priced-base",
    "priced-static",
    "priced-prices",
    "priced-stack",
    "priced-fitted",
    "priced-joint",
];

const ADAPTIVE: &[&str] = &["priced-static-original", "priced-static-adaptive"];

const CONDITIONAL: &[&str] = &[
    "conditional-platform",
    "conditional-prices",
    "conditional-attention",
    "conditional-joint",
    "conditional-clamped",
];

fn load_joint(d: &Path, name: &str) -> pixelflow_codegen::dag_attention::local::platform::Joint {
    let p: pixelflow_codegen::dag_attention::local::platform::Joint = serde_json::from_str(
        &read_to_string(d.join(format!("{name}.json"))).expect("missing priced policy"),
    )
    .expect("invalid priced policy");
    assert_eq!(
        u64::from(p.local.applications.get()),
        CAP,
        "wrong policy allowance"
    );
    p
}

fn model_for(d: &Path, label: &str) -> SearchModel {
    if let Some(name) = label.strip_prefix("ranked-") {
        assert!(
            matches!(name, "platform" | "joint" | "candidate"),
            "unknown ranked checkpoint"
        );
        return load_joint(d, name).model();
    }
    if let Some(name) = label.strip_prefix("conditional-") {
        assert!(
            CONDITIONAL.contains(&label),
            "unknown conditional checkpoint {name}"
        );
        return load_joint(d, name).model();
    }
    if let Some(name) = label.strip_prefix("priced-") {
        assert!(
            PRICED.contains(&label) || ADAPTIVE.contains(&label) || label == "priced-transfer",
            "unknown static checkpoint {name}"
        );
        return load_joint(d, name).static_model();
    }
    mode(d, label).model()
}

fn uses_rank(label: &str) -> bool {
    !matches!(label, "rows-platform" | "priced-platform") && !CONDITIONAL.contains(&label)
}

fn single(d: &Path, label: &str) {
    let model = model_for(d, label);
    let rank = uses_rank(label).then(|| Rank::load(d));
    let job = Job {
        rank: rank.as_ref(),
    };
    let block: usize = std::env::var("PF_COMPARE_BLOCK").unwrap().parse().unwrap();
    let inputs = evaluation();
    for shift in 0..inputs.len() {
        let i = (shift + block * 5) % inputs.len();
        let src = &inputs[i];
        let mut p = job.compile(src, &model);
        let file = d.join(format!("images/{}.{label}.bin", src.name));
        assert!(
            p.image == std::fs::read(file).expect("missing scene archive"),
            "unstable scene {}",
            src.name
        );
        let initial = p.frame.data.iter().map(|v| v.0).collect::<Vec<_>>();
        for _ in 0..8 {
            p.sample();
        }
        let samples = (0..32).map(|_| ticks(p.sample())).collect::<Vec<_>>();
        assert!(
            p.frame.data.iter().map(|v| v.0).eq(initial),
            "unstable frame {}",
            src.name
        );
        let distinct = p
            .frame
            .data
            .iter()
            .map(|v| v.0)
            .collect::<BTreeSet<_>>()
            .len();
        println!(
            "{}",
            json!({"source":src.name,"key":src.key(),"compile":p.log,"samples":samples,"distinct":distinct})
        );
    }
}
fn audit(d: &Path, arms: &[&str]) {
    let rank = arms
        .iter()
        .any(|label| uses_rank(label))
        .then(|| Rank::load(d));
    let inputs = evaluation();
    create_dir(d.join("images")).unwrap();
    let mut log = File::create_new(d.join("coverage.jsonl")).unwrap();
    for &label in arms {
        let m = model_for(d, label);
        let job = Job {
            rank: rank.as_ref().filter(|_| uses_rank(label)),
        };
        let mut ranked = 0;
        for src in &inputs {
            let entry = job.compile(src, &m);
            ranked += entry.log["ranked"].as_u64().unwrap();
            let sink = Arc::new(Mutex::new(census::Visit::default()));
            job.verify_coverage(src, &m, &entry, sink.clone());
            std::fs::write(
                d.join(format!("images/{}.{label}.bin", src.name)),
                entry.image,
            )
            .unwrap();
            let visit = sink.lock().unwrap();
            writeln!(
                log,
                "{}",
                json!({"source":src.name,"arm":label,"compile":entry.log,"decisions":*visit})
            )
            .unwrap();
        }
        assert_eq!(
            ranked > 0,
            job.rank.is_some(),
            "unexpected rank activity on {label}"
        );
    }
}
pub(super) fn run(mode: &str, d: &Path) {
    match mode {
        "rows-paths" => paths::compare(d),
        "rows-confirm-paths" => paths::confirm(d),
        "rows-index" => census::inventory(d, census::TrainingSet::Cpu),
        "rows-index-mixed" => census::inventory(d, census::TrainingSet::Mixed),
        "rows-fit" => learn::fit(d),
        "rows-contrast" => learn::contrast(d),
        "rows-audit" => audit(d, &["rows-platform", "rows-base", "rows-static", "rows"]),
        "rows-platform-index" => census::inventory(d, census::TrainingSet::Platform),
        "rows-joint" => learn::platform::fit(d, learn::price::Axes::Both, None),
        "rows-ranked-joint" => {
            learn::platform::fit(d, learn::price::Axes::Both, Some(&Rank::load(d)))
        }
        "rows-prices" => learn::platform::fit(d, learn::price::Axes::Prices, None),
        "rows-ranked-prices" => {
            learn::platform::fit(d, learn::price::Axes::Prices, Some(&Rank::load(d)))
        }
        "rows-attention" => learn::platform::fit(d, learn::price::Axes::Attention, None),
        "rows-ranked-attention" => {
            learn::platform::fit(d, learn::price::Axes::Attention, Some(&Rank::load(d)))
        }
        "rows-ranked-audit" => audit(d, &["ranked-platform", "ranked-joint", "ranked-candidate"]),
        "rows-conditional-audit" => audit(d, CONDITIONAL),
        "rows-static-prices" => learn::priced::fit(d),
        "rows-adaptive-audit" => audit(d, ADAPTIVE),
        "rows-priced-audit" => audit(d, PRICED),
        "rows-priced-transfer-audit" => audit(d, &[PRICED, &["priced-transfer"]].concat()),
        s if (s.starts_with("rows-ranked-")
            || s.starts_with("rows-priced-")
            || s.starts_with("rows-conditional-"))
            && s.ends_with("-single") =>
        {
            single(
                d,
                s.strip_prefix("rows-")
                    .unwrap()
                    .strip_suffix("-single")
                    .unwrap(),
            )
        }
        s if s.ends_with("-single") => single(d, s.strip_suffix("-single").unwrap()),
        _ => panic!("unknown registry experiment {mode}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_codegen::dag_attention::local::platform::Joint;
    use pixelflow_search::egraph::decision::{choice, pass};

    #[test]
    fn conditional_controls_keep_ordinary_rewrite_order() {
        assert!(uses_rank("priced-joint"));
        assert!(uses_rank("rows-static"));
        assert!(!uses_rank("priced-platform"));
        for label in CONDITIONAL {
            assert!(!uses_rank(label));
        }
    }

    // The recorded register costs belong to the Apple Silicon training host.
    // Exercise the three saved extraction rows against the test host's own
    // calibration. Full-checkpoint replay still requires a matching target.
    fn extraction_fixture(mut local: Local) -> Joint {
        const ROWS: [&str; 3] = [
            "costs.extraction.run_shared",
            "costs.extraction.keep_tree",
            "costs.extraction.choice",
        ];
        #[derive(Deserialize)]
        struct Template {
            values: Vec<(String, String, u32, u32)>,
        }

        let saved: Template =
            serde_json::from_value(serde_json::to_value(&local.template).unwrap()).unwrap();
        let stock = platform_search_model().coefficients();
        let mut prices = BTreeMap::new();
        for (row, col, base, replacement) in saved.values {
            if ROWS.contains(&row.as_str()) {
                assert!(
                    prices.insert((row, col), (base, replacement)).is_none(),
                    "duplicate extraction price"
                );
            }
        }
        let mut alt = stock.clone();
        for (&(row, col), value) in &mut alt {
            if ROWS.contains(&row) {
                let (base, replacement) = prices
                    .remove(&(row.to_owned(), col.to_owned()))
                    .expect("missing extraction price");
                assert_eq!(*value, base, "changed extraction prior {row}.{col}");
                *value = replacement;
            } else if !budget(row) {
                *value ^= 1;
            }
        }
        assert!(prices.is_empty(), "unknown extraction prices {prices:?}");
        local.template = Policy::new(&stock, &alt);
        local.gates.retain(|g| ROWS.contains(&g.row.as_str()));
        Joint::new(local)
    }

    #[test]
    fn adaptive_pair_preserves_edit_rank_and_switches_shared_pricing() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/joint/checkpoints/adaptive");
        // The checked-in adaptive checkpoint predates later additive ops/rules
        // (matching `extraction_fixture` above); verify its schema, op-prefix
        // compatibility, and gate/label invariants without forging `rank.json`.
        let _rank = Rank::read_saved(&dir);
        let [original, adaptive] = ["static-original.json", "static-adaptive.json"].map(|name| {
            let joint: Joint =
                serde_json::from_str(&read_to_string(dir.join(name)).unwrap()).unwrap();
            assert_eq!(u64::from(joint.local.applications.get()), CAP);
            assert!(joint.interactions.is_empty());
            joint
        });
        assert_eq!(original.prices, adaptive.prices);
        let [old, new] = [original, adaptive].map(|joint| {
            let model = extraction_fixture(joint.local).static_model();
            let local = model.focused_query("extract", &|_| panic!("static gate probed the graph"));
            local.costs.extraction.clone()
        });
        assert_eq!(old.run_shared.classes, 4);
        assert_eq!(old.choice.tree, 2);
        assert_eq!(old.choice.nodes, 4);
        assert_eq!(
            new.run_shared,
            pass::Weights {
                fixed: 4096,
                ..pass::Weights::ZERO
            }
        );
        assert_eq!(
            new.keep_tree,
            pass::Weights {
                classes: 1,
                ..pass::Weights::ZERO
            }
        );
        assert_eq!(
            new.choice,
            choice::Weights {
                dag: 1,
                ..choice::Weights::ZERO
            }
        );
    }
}
