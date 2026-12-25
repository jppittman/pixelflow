//! Direct, site-local GF(2) decisions. Only the numeric prices of feasible
//! alternatives may change. Preserve the application's search envelope.
use super::*;
use crate::joint::{Corpus, Suites};
use pixelflow_codegen::dag_attention::{Policy, local::Local};
use pixelflow_search::egraph::decision::{budget, focus::Probe};
use std::collections::BTreeMap;
mod census;
mod learn;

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
struct Job<'a> {
    rank: &'a Arc<Rank>,
    scope: Scope,
}
impl Job<'_> {
    fn compile(&self, src: &Source, policy: &SearchModel) -> Entry {
        let start = Instant::now();
        let _fixed = policy.focused("budget", src.a.term(src.r));
        let model = policy.focused("row", src.a.term(src.r)).into_owned();
        let arm = Arm::Rows(self.rank.clone(), Arc::new(model.clone()));
        let mut graph = Graph::new(src, &arm, start, None, self.scope);
        assert!(graph.q.is_none());
        let searched = start.elapsed();
        let t = graph.extract(src, None, &model.costs);
        let extracted = start.elapsed();
        let binary =
            compile_term_with_schedule(t.a.term(t.r), SHAPE, &model).expect("emit selected term");
        let elapsed = start.elapsed();
        assert!(
            elapsed <= WALL,
            "{} exceeded {:?} ({elapsed:?})",
            src.name,
            WALL
        );
        let image = binary.code.as_bytes().to_vec();
        let log = json!({"key":t.key(),"ns":elapsed.as_nanos(),"charged":graph.stats.applications+graph.report.applied(),
            "search":searched.as_nanos(),"extract":(extracted-searched).as_nanos(),"emit":(elapsed-extracted).as_nanos(),
            "stop":format!("{:?}",graph.stats.stop),"classes":graph.stats.classes,"bytes":image.len(),"cost":t.dag,"proof":graph.report});
        Entry {
            t,
            model,
            image,
            log,
        }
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
fn mode(d: &Path, label: &str) -> (Local, Scope) {
    match label {
        "rows-base" => (blank(), Scope::Unrestricted),
        "rows-static" => (load(d, "rows-static.json"), Scope::Unrestricted),
        "rows" => (load(d, "rows.json"), Scope::Unrestricted),
        "rows-factored" => (load(d, "rows.json"), Scope::Zero64),
        _ => panic!("bad policy {label}"),
    }
}
fn single(d: &Path, label: &str) {
    let (p, scope) = mode(d, label);
    let model = p.model();
    let rank = Rank::load(d);
    let job = Job { rank: &rank, scope };
    let block: usize = std::env::var("PF_COMPARE_BLOCK").unwrap().parse().unwrap();
    let mut clock = BenchSession::new();
    let inputs = evaluation();
    for shift in 0..=inputs.len() {
        let i = (shift + inputs.len() - 1 + block * 5) % inputs.len();
        let src = &inputs[i];
        let p = job.compile(src, &model);
        if shift == 0 {
            continue;
        }
        let file = d.join(format!("images/{}.{label}.bin", src.name));
        assert_eq!(
            p.image,
            std::fs::read(file).expect("missing benchmark image"),
            "unstable {}",
            src.name
        );
        let run = clock
            .interleave_checked(
                [p.t.arm(&p.model)],
                &[p.image.as_slice()],
                Trial {
                    shape: SHAPE,
                    seed: 9200 + (block * 12 + i) as u64,
                    rounds: 32,
                },
            )
            .expect("timed image mismatch");
        let drift = run.sentinel.normalization().get();
        let samples = run.timings[0]
            .samples
            .iter()
            .map(|x| ticks(x.get() / drift))
            .collect::<Vec<_>>();
        println!(
            "{}",
            json!({"source":src.name,"key":src.key(),"selected":p.t.key(),"ns":p.log["ns"],
            "applications":p.log["charged"],"stop":p.log["stop"],"samples":samples})
        );
    }
}
fn audit(d: &Path) {
    let rank = Rank::load(d);
    // Construct and compile the controls in the same host environment as
    // single(). Its benchmark prelude runs before creating the fixtures.
    let _clock = BenchSession::new();
    let inputs = evaluation();
    create_dir(d.join("images")).unwrap();
    let mut log = File::create_new(d.join("coverage.jsonl")).unwrap();
    for label in ["rows-base", "rows-static", "rows", "rows-factored"] {
        let (p, scope) = mode(d, label);
        let m = p.model();
        let job = Job { rank: &rank, scope };
        for src in &inputs {
            let entry = job.compile(src, &m);
            let sink = Arc::new(Mutex::new(census::Visit::default()));
            let checked = job.compile(src, &census::observe(m.clone(), sink.clone()));
            assert!(
                entry.image == checked.image,
                "instrumentation changed {}",
                src.name
            );
            assert_eq!(entry.t.key(), checked.t.key());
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
    }
}
pub(super) fn run(mode: &str, d: &Path) {
    match mode {
        "rows-index" => census::inventory(d),
        "rows-fit" => learn::fit(d),
        "rows-contrast" => learn::contrast(d),
        "rows-audit" => audit(d),
        s if s.ends_with("-single") => single(d, s.strip_suffix("-single").unwrap()),
        _ => panic!("unknown registry experiment {mode}"),
    }
}
