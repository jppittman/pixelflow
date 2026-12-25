//! A learned arm is (expression cost, physical sweep). One graph, one
//! extraction and one emission at inference. During fitting only, evaluate
//! the crossed decisions in the same kernel, caller slots and graph.
mod boxes;
mod comparison;
pub(super) mod direct;
mod domain;
mod factors;
use super::*;
use pixelflow_codegen::{emit::compile_term_with_schedule, platform_search_model};
use pixelflow_ir::{LatticeShape, Variance};
use pixelflow_pipeline::jit_bench::lattice::{LatticeRun, Trial};
use pixelflow_search::{
    egraph::{
        decision::{Extraction as Decisions, SearchModel},
        native::{CostFunction, CostModel, CostNode, EClassId, EGraph, OptimizerStats, witness},
    },
    runtime::tiles::{
        Frequencies,
        sweep::{SweepOrder, Weights},
    },
};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct PairPlan {
    // True -> price X as the outer loop and repeat Y for each X batch.
    price_columns: bool,
    // True -> place the column group in the outer loop.
    emit_columns: bool,
}
impl PairPlan {
    fn index(self) -> usize {
        usize::from(self.price_columns) + 2 * usize::from(self.emit_columns)
    }
}

struct Tariff<'a> {
    base: &'a CostModel,
    visits: Frequencies,
}
impl CostFunction for Tariff<'_> {
    fn evaluations(&self, shape: LatticeShape, v: Variance) -> u64 {
        assert_eq!(shape, SHAPE);
        let row = if v.depends_on_binder() {
            3
        } else {
            usize::from(v.depends_on_x()) + 2 * usize::from(v.depends_on_y())
        };
        self.visits.0[row]
    }
    fn node_cost(&self, n: CostNode<'_>) -> usize {
        self.base.node_cost(n)
    }
    fn extraction(&self) -> &Decisions {
        self.base.extraction()
    }
    fn trips(&self, h: pixelflow_ir::FoldHeader) -> u64 {
        self.base.trips(h)
    }
}
const AXIS: [SweepOrder; 2] = [SweepOrder::Rows, SweepOrder::Columns];

#[derive(Clone, Copy, PartialEq, Eq)]
enum SupportMode {
    Bucket,
    Fingerprint,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Origin {
    Absolute,
    Residual,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Credit {
    Joint,
    Marginal,
}

fn visits(axis: SweepOrder) -> Frequencies {
    let [w, h] = SHAPE.extent().map(u64::from);
    let lanes = u64::try_from(pixelflow_codegen::jit_vector_bytes() / size_of::<f32>()).unwrap();
    assert!(lanes > 0 && w.is_multiple_of(lanes));
    let b = w / lanes;
    if axis == SweepOrder::Columns {
        Frequencies([1, b, b * h, b * h])
    } else {
        Frequencies([1, b * h, h, b * h])
    }
}
fn order(axis: SweepOrder) -> SearchModel {
    let mut m = platform_search_model().clone();
    let extra = Weights {
        stores: 1,
        ..Weights::ZERO
    };
    (m.sweep.rows, m.sweep.columns) = if axis == SweepOrder::Columns {
        (extra, Weights::ZERO)
    } else {
        (Weights::ZERO, extra)
    };
    m
}
fn policy(dir: &Path, name: &str) -> Arm {
    let h: Head = serde_json::from_str(&read_to_string(dir.join(name)).unwrap()).unwrap();
    assert_eq!(h.labels, roster().0);
    Arm::Learned(Arc::new(h))
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scope {
    Unrestricted,
    Zero64,
}
struct Graph {
    optimizer: pixelflow_search::egraph::native::Optimizer,
    report: factors::Report,
    g: EGraph,
    root: EClassId,
    stats: OptimizerStats,
    q: Option<Query>,
}
impl Graph {
    fn new(
        src: &Source,
        arm: &Arm,
        start: Instant,
        dict: Option<&Dictionary>,
        scope: Scope,
    ) -> Self {
        let t = src.a.term(src.r);
        let mut opt = optimizer();
        if let Arm::Rows(_, model) = arm {
            opt = opt.model(model);
        }
        let (mut graph, seed) = seed_with_witness(t, &opt).unwrap();
        let mut report = factors::Report::default();
        if scope == Scope::Zero64 {
            assert_eq!(SHAPE.extent(), [64, 64]);
            report.specialize(&mut graph, &seed);
            assert!(report.applied() < CAP);
            opt = opt.budget(Budget::Applications(CAP - report.applied()));
        }
        let structured = match arm {
            Arm::Direct(head) | Arm::Rows(head, _) => {
                assert!(dict.is_none(), "local policy cannot read the legacy sketch");
                head.bind(&mut graph);
                None
            }
            Arm::Stock => None,
            _ => {
                let (q, structured) = if let Some(d) = dict {
                    d.read(t)
                } else {
                    let q = query(t);
                    (q, q)
                };
                let ranker = arm.clone();
                graph.rank_bound_edits(move |b| ranker.order(q, b));
                Some(structured)
            }
        };
        opt = opt.hard_ceiling(
            WALL.checked_sub(start.elapsed())
                .expect("setup exhausted ceiling"),
        );
        let stats = opt.saturate_term(&mut graph);
        assert!(stats.applications + report.applied() <= CAP);
        assert!(!matches!(
            stats.stop,
            pixelflow_search::egraph::native::SaturationStop::Timeout
        ));
        let g = graph.into_graph();
        let root = g.find(seed.root);
        Self {
            optimizer: opt,
            g,
            root,
            stats,
            q: structured,
            report,
        }
    }
    // All choices, including the shared pass and exact root replays,
    // see the same scope frequencies.
    fn extract(&mut self, src: &Source, cols: Option<bool>, base: &CostModel) -> Term {
        let (choices, price) = if let Some(columns) = cols {
            let c = Tariff {
                base,
                visits: visits(AXIS[usize::from(columns)]),
            };
            witness::extract_under(&self.g, self.root, &c, SHAPE, witness::Ties::Insertion)
        } else {
            let incumbent = self
                .optimizer
                .extract(&self.g, self.root, self.stats.clone());
            (incumbent.choices().to_vec(), incumbent.cost)
        };
        self.report.selected(&self.g, self.root, &choices);
        let (a, r) = witness::arena_of(&self.g, self.root, &choices);
        let (a, r) = a.relink(r, src.a.buffers(), src.a.uniforms());
        let (a, r) = pixelflow_ir::passes::lower_dwrt_owned(&a, r).expect("legalize");
        assert_eq!(a.uniforms(), src.a.uniforms());
        Term {
            a,
            r,
            dag: price.dag,
        }
    }
}
struct Term {
    a: ExprArena,
    r: ExprId,
    dag: usize,
}
impl Term {
    fn key(&self) -> u64 {
        self.a.term(self.r).key().bits()
    }
    fn arm<'a>(&'a self, m: &'a SearchModel) -> (&'a ExprArena, ExprId, &'a SearchModel) {
        (&self.a, self.r, m)
    }
}

fn training() -> Vec<Source> {
    use pixelflow_pipeline::shader_bench::pixel_shader_64;
    let mut train = flat::Suite::new().cases;
    for name in [
        "cosine_palette",
        "smooth_min_scene",
        "mandelbrot_distance",
        "star_sdf",
        "gyroid_slice",
        "plasma",
        "domain_warp_fbm",
    ] {
        train.push((
            name.into(),
            pixel_shader_64(name).expect("training fixture"),
        ));
    }
    let mut result = Vec::new();
    for (i, (name, k)) in train.iter().enumerate() {
        for combine in [false, true] {
            let second = &train[(i + 7) % train.len()];
            let field = if combine { k.mul(&second.1) } else { k.clone() };
            for swap in [false, true] {
                let mut s = Source::kernel(
                    format!(
                        "{name}/{}{}",
                        if combine { &second.0 } else { "single" },
                        if swap { "/yx" } else { "/xy" }
                    ),
                    field.clone(),
                );
                if swap {
                    let x = s.a.push_var(0);
                    let y = s.a.push_var(1);
                    s.r = s.a.substitute_vars_with(s.r, &[(0, y), (1, x)]);
                }
                result.push(s);
            }
        }
    }
    result
}
fn timings(run: &LatticeRun) -> Value {
    let rows=run.timings.iter().map(|r|json!({"same":r.identical_to,"ns":r.samples.iter().map(|v|ticks(v.get())).collect::<Vec<_>>(),
        "bytes":r.bytes,"spills":r.spill_count,"different":r.num.changed_outputs,"max_abs":r.num.max_abs,"nonfinite":r.num.nonfinite_mismatches})).collect::<Vec<_>>();
    json!(rows)
}
fn collect(dir: &Path) {
    collect_under(dir, policy(dir, "head.json"));
}
fn collect_under(dir: &Path, arm: Arm) {
    let inputs = training();
    let mut clock = crate::joint::calibrated();
    let mut out = File::create_new(dir.join("corners.jsonl")).unwrap();
    let mut keys = BTreeSet::new();
    let held = values(&dir.join("held.jsonl"))
        .into_iter()
        .map(|r| r["key"].as_u64().unwrap())
        .collect::<BTreeSet<_>>();
    assert_eq!(held.len(), 12);
    let rows = order(SweepOrder::Rows);
    let cols = order(SweepOrder::Columns);
    let mut cases = 0;
    for (i, src) in inputs.iter().enumerate() {
        assert!(
            !held.contains(&src.key()),
            "held-out input used in training"
        );
        if !keys.insert(src.key()) {
            eprintln!("duplicate training input {}", src.name);
            continue;
        }
        eprintln!("training {i}/{} {}", inputs.len(), src.name);
        let start = Instant::now();
        let mut graph = Graph::new(src, &arm, start, None, Scope::Unrestricted);
        let search = start.elapsed();
        let a = graph.extract(src, Some(false), &platform_search_model().costs);
        let b = graph.extract(src, Some(true), &platform_search_model().costs);
        let mut blocks = vec![];
        for pass in 0..2 {
            let trial = Trial {
                shape: SHAPE,
                seed: 81450 + pass * 5000 + i as u64,
                rounds: 16,
            };
            let run = clock
                .interleave_portfolio(
                    [a.arm(&rows), b.arm(&rows), a.arm(&cols), b.arm(&cols)],
                    trial,
                )
                .expect("measure joint choice");
            blocks.push(timings(&run));
        }
        writeln!(out,"{}",json!({"version":study_version(),"source":src.name,"key":src.key(),"q":graph.q,"apps":graph.stats.applications,"search":search.as_nanos(),"terms":[a.key(),b.key()],"costs":[a.dag,b.dag],"blocks":blocks})).unwrap();
        cases += 1;
    }
    assert_eq!(keys.len(), cases);
    writeln!(
        File::create_new(dir.join("corners.complete")).unwrap(),
        "{cases}"
    )
    .unwrap();
}

pub(super) fn run(mode: &str, dir: &Path) {
    match mode {
        "joint-compare" => comparison::run(dir),
        "joint-domain" => domain::run(dir, 16),
        "joint-smoke" => domain::run(dir, 1),
        "joint-collect" => collect(dir),
        "joint-fit" => fit(dir, Weighting::Raw),
        "joint-fit-balanced" => fit(dir, Weighting::PerKernel),
        "joint-keys" => tokens(dir),
        "joint-filtered" => held(dir, SupportMode::Fingerprint),
        "joint-filtered-single" => single_joint(dir, SupportMode::Fingerprint, Scope::Unrestricted),
        "joint-factored-single" => single_joint(dir, SupportMode::Fingerprint, Scope::Zero64),
        "joint-eval" => held(dir, SupportMode::Bucket),
        "joint-single" => single_joint(dir, SupportMode::Bucket, Scope::Unrestricted),
        _ => panic!("unknown joint mode {mode}"),
    }
}

// Call the existing target sweep matrix on the unextracted term. This
// baseline is available before either decision. Residual heads can flip
// either or both outputs. Neither model reads kernel names or holdout clocks.
fn prior(src: &Source) -> bool {
    let lanes = u32::try_from(pixelflow_codegen::jit_vector_bytes() / size_of::<f32>()).unwrap();
    platform_search_model().sweep_order(&src.a, src.r, SHAPE, lanes) == SweepOrder::Columns
}
#[derive(Copy, Clone, Debug, Serialize, Deserialize)]
struct Joint {
    residual: bool,
    expr: Column,
    sweep: Column,
}
impl Joint {
    fn predict(self, q: Query, baseline: SweepOrder) -> PairPlan {
        let base = baseline == SweepOrder::Columns && self.residual;
        PairPlan {
            price_columns: base ^ self.expr.score(q),
            emit_columns: base ^ self.sweep.score(q),
        }
    }
}
#[derive(Clone, Serialize)]
struct Sample {
    name: String,
    q: Query,
    baseline: bool,
    loss: [i64; 4],
    periods: [[i64; 4]; 2],
}
// Parts per million of the fastest measured time. Equal images share all
// observations. The four prices encode a full Boolean loss table.
fn regret(blocks: &[Value]) -> [i64; 4] {
    let mut samples: [Vec<u64>; 4] = std::array::from_fn(|_| Vec::new());
    let mut reps = None;
    for block in blocks {
        let rows = block.as_array().unwrap();
        assert_eq!(rows.len(), 4);
        let same: [usize; 4] = std::array::from_fn(|i| rows[i]["same"].as_u64().unwrap() as usize);
        assert_eq!(same, *reps.get_or_insert(same));
        for (row, &j) in rows.iter().zip(&same) {
            let data = row["ns"].as_array().unwrap();
            assert_eq!(data.len(), 16);
            samples[j].extend(data.iter().map(|v| v.as_u64().unwrap()));
        }
    }
    let medians = samples.map(|mut s| {
        s.sort_unstable();
        if s.is_empty() {
            0
        } else {
            s[s.len() / 2 - 1] + s[s.len() / 2]
        }
    });
    let t = reps.expect("no comparisons").map(|i| medians[i]);
    let fastest = *t.iter().min().unwrap();
    assert_ne!(fastest, 0);
    t.map(|x| i64::try_from(u128::from(x - fastest) * 1_000_000 / u128::from(fastest)).unwrap())
}

fn objective(model: Joint, data: &[Sample]) -> i64 {
    data.iter()
        .map(|s| s.loss[model.predict(s.q, AXIS[usize::from(s.baseline)]).index()])
        .try_fold(0i64, i64::checked_add)
        .unwrap()
}
#[derive(Serialize)]
struct Step {
    policy: Joint,
    gain: i64,
    transition: Option<(Direction, usize)>,
    loss: i64,
}
fn fit_joint(data: &[Sample], origin: Origin, credit: Credit) -> Vec<Step> {
    let residual = origin == Origin::Residual;
    let coupled = credit == Credit::Joint;
    let mut p = Joint {
        residual,
        expr: Column::default(),
        sweep: Column::default(),
    };
    let mut steps = vec![Step {
        policy: p,
        transition: None,
        loss: objective(p, data),
        gain: 0,
    }];
    let basis = queries(&data.iter().map(|s| s.q).collect::<Vec<_>>());
    let supports = Supports::new(&basis, Objective::Pullback);
    let mut factors = vec![];
    for (case, s) in data.iter().enumerate() {
        let offset = if residual && s.baseline { 3 } else { 0 };
        if coupled {
            for (k, &weight) in s.loss.iter().enumerate() {
                if weight != 0 {
                    factors.push(Factor {
                        case,
                        x: 0,
                        y: Some(1),
                        bad: 1 << (k ^ offset),
                        weight,
                    });
                }
            }
        } else {
            // Independent control averages each action across both settings
            // of the other decision, excluding the mixed term.
            for row in 0..2 {
                for v in 0..2 {
                    let weight = s
                        .loss
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| ((i ^ offset) >> row) & 1 == v)
                        .map(|(_, x)| *x)
                        .sum::<i64>();
                    factors.push(Factor {
                        case,
                        x: row,
                        y: None,
                        bad: 1 << v,
                        weight,
                    });
                }
            }
        }
    }
    let prices = Prices::default();
    let mut forward = Parity::zero(2, &basis, prices);
    let mut backward = Pullback::new(&supports, 2, &factors, prices);
    while let Some(((x, y), bit, gain)) = backward.step(&factors, forward.result()) {
        let before = loss(&factors, forward.result());
        for j in std::iter::once(x).chain(y) {
            match j {
                0 => p.expr.flip(bit),
                1 => p.sweep.flip(bit),
                _ => unreachable!(),
            }
        }
        apply_direction(&mut forward, (x, y), bit);
        let after = loss(&factors, forward.result());
        assert_eq!(before - after, gain);
        let actual = objective(p, data);
        if coupled {
            assert_eq!(
                actual, after,
                "Boolean joint gain disagrees with measured table"
            );
        }
        assert!(gain > 0);
        steps.push(Step {
            policy: p,
            transition: Some(((x, y), bit)),
            gain,
            loss: actual,
        });
    }
    steps
}
fn at(log: &[Step], step: usize) -> Joint {
    log[step.min(log.len() - 1)].policy
}
fn save(dir: &Path, name: &str, value: &impl Serialize) {
    let mut f = File::create_new(dir.join(name)).unwrap();
    serde_json::to_writer(&mut f, value).unwrap();
    writeln!(f).unwrap();
}
fn fit(dir: &Path, weighting: Weighting) {
    let _ranker = policy(dir, "head.json");
    let cases = values(&dir.join("corners.jsonl"));
    assert_eq!(
        cases.len(),
        read_to_string(dir.join("corners.complete"))
            .unwrap()
            .trim()
            .parse::<usize>()
            .unwrap()
    );
    let inputs = training();
    let sources = inputs
        .iter()
        .map(|s| (s.key(), s))
        .collect::<BTreeMap<_, _>>();
    let mut samples = Vec::new();
    for v in cases {
        assert_eq!(v["version"], study_version(), "stale corner measurements");
        let src = sources[&v["key"].as_u64().unwrap()];
        assert_eq!(src.name, v["source"]);
        let q = query(src.a.term(src.r));
        assert_eq!(json!(q), v["q"]);
        let blocks = v["blocks"].as_array().unwrap();
        assert_eq!(blocks.len(), 2);
        samples.push(Sample {
            name: src.name.clone(),
            q,
            baseline: prior(src),
            loss: regret(blocks),
            periods: [regret(&blocks[..1]), regret(&blocks[1..])],
        });
    }
    save(dir, "raw-labels.json", &samples);
    let mut totals = BTreeMap::new();
    for s in &samples {
        let family = s.name.rsplit_once('/').expect("orientation").0.to_owned();
        let v = totals.entry(family).or_insert(0i64);
        *v = v.checked_add(s.loss.iter().sum()).unwrap();
    }
    for s in &mut samples {
        let family = s.name.rsplit_once('/').unwrap().0;
        s.loss = s.loss.map(|x| weighting.weight(x, totals[family]));
    }
    save(dir, "mass.json", &totals);
    save(dir, "labels.json", &samples);
    // Leave one source and all composites containing it out of each fit.
    // Validation uses only its stand-alone XY and YX variants. Never choose
    // an update budget or representation by looking at the 12 test shaders.
    let families = samples
        .iter()
        .map(|s| s.name.split('/').next().unwrap())
        .collect::<BTreeSet<_>>();
    let mut cv = Vec::new();
    let mut candidates = Vec::new();
    for origin in [Origin::Absolute, Origin::Residual] {
        let residual = origin == Origin::Residual;
        let full = fit_joint(&samples, origin, Credit::Joint);
        let mut scores = vec![0i64; full.len()];
        for name in &families {
            let train = samples
                .iter()
                .filter(|s| !s.name.split('/').take(2).any(|x| x == *name))
                .cloned()
                .collect::<Vec<_>>();
            let validation = samples
                .iter()
                .filter(|s| s.name.starts_with(&format!("{name}/single/")))
                .cloned()
                .collect::<Vec<_>>();
            assert!(!validation.is_empty());
            let log = fit_joint(&train, origin, Credit::Joint);
            for (k, score) in scores.iter_mut().enumerate() {
                *score = score
                    .checked_add(objective(at(&log, k), &validation))
                    .unwrap();
            }
        }
        save(
            dir,
            if residual {
                "residual.json"
            } else {
                "absolute.json"
            },
            &full,
        );
        for (i, &loss) in scores.iter().enumerate() {
            cv.push(json!({"residual":residual,"steps":i,"loss":loss}));
            if i > 0 {
                candidates.push((loss, i, origin, at(&full, i)));
            }
        }
        eprintln!(
            "residual {residual} full {} -> {} after {} updates, validation {scores:?}",
            full[0].loss,
            full.last().unwrap().loss,
            full.len() - 1
        );
    }
    let (_, n, origin, chosen) = candidates
        .into_iter()
        .min_by_key(|&(v, i, r, _)| (v, i, r))
        .unwrap();
    let full = fit_joint(&samples, origin, Credit::Joint);
    let independent = fit_joint(&samples, origin, Credit::Marginal);
    let indexed = |p: Joint| {
        samples
            .iter()
            .map(|s| p.predict(s.q, AXIS[usize::from(s.baseline)]).index())
            .collect::<Vec<_>>()
    };
    let fixed = (0..4)
        .min_by_key(|&i| samples.iter().map(|s| s.loss[i]).sum::<i64>())
        .unwrap();
    let bias = |v| Column {
        bias: v,
        ..Column::default()
    };
    let mut models = BTreeMap::new();
    models.insert("joint", chosen);
    models.insert("full", full.last().unwrap().policy);
    models.insert("independent", at(&independent, n));
    models.insert(
        "prior",
        Joint {
            residual: true,
            expr: bias(false),
            sweep: bias(false),
        },
    );
    models.insert(
        "fixed",
        Joint {
            residual: false,
            expr: bias(fixed & 1 != 0),
            sweep: bias(fixed & 2 != 0),
        },
    );
    for (name, m) in &models {
        let which = indexed(*m);
        let counts: [usize; 4] = std::array::from_fn(|i| which.iter().filter(|&&k| k == i).count());
        eprintln!(
            "{name} objective {} outcomes {counts:?}",
            objective(*m, &samples)
        );
    }
    save(
        dir,
        "fit.json",
        &json!({"steps":n,"residual":chosen.residual,"cv":cv,"fixed":fixed,"independent":independent}),
    );
    save(dir, "joint.json", &models);
}

const ARMS: &[&str] = &[
    "learned",
    "static",
    "prior",
    "fixed",
    "joint",
    "full",
    "independent",
    "expression",
    "schedule",
    "rr",
    "cr",
    "rc",
    "cc",
];

struct Experiment {
    direct: Option<direct::Heads>,
    dictionary: Option<Dictionary>,
    rank: Arm,
    fixed: Arm,
    models: BTreeMap<String, Joint>,
}
struct Entry {
    t: Term,
    model: SearchModel,
    image: Vec<u8>,
    log: Value,
}
impl Experiment {
    fn open(dir: &Path, mode: SupportMode) -> Self {
        let rank = policy(dir, "head.json");
        let fixed = policy(dir, "prior.json");
        let models =
            serde_json::from_str(&read_to_string(dir.join("joint.json")).unwrap()).unwrap();
        Self {
            direct: None,
            dictionary: (mode == SupportMode::Fingerprint).then(|| {
                serde_json::from_str(&read_to_string(dir.join("dictionary.json")).unwrap()).unwrap()
            }),
            rank,
            fixed,
            models,
        }
    }
    fn compile(&self, src: &Source, arm: &str) -> Entry {
        self.compile_in(src, arm, Scope::Unrestricted)
    }
    fn compile_in(&self, src: &Source, arm: &str, scope: Scope) -> Entry {
        let start = Instant::now();
        let rank = if arm == "stock" {
            &Arm::Stock
        } else if arm == "static" {
            &self.fixed
        } else {
            &self.rank
        };
        let mut graph = Graph::new(src, rank, start, self.dictionary.as_ref(), scope);
        let search = start.elapsed();
        let local = self.direct.as_ref();
        let base = local.filter(|_| arm != "rank").map(|_| prior(src));
        let (expr, mut sweep) = if let Some(heads) = local {
            assert!(graph.q.is_none());
            match arm {
                "rank" => (None, None),
                "prior" | "sweep" => (base, base),
                "price" | "joint" => (Some(base.unwrap() ^ heads.price(&graph)), base),
                _ => panic!("unknown direct experiment arm {arm}"),
            }
        } else {
            match arm {
                "stock" | "learned" | "static" => (None, None),
                "rr" | "cr" | "rc" | "cc" => (Some(arm.starts_with('c')), Some(arm.ends_with('c'))),
                a => {
                    let label = if matches!(a, "expression" | "schedule") {
                        "joint"
                    } else {
                        a
                    };
                    let model = self.models[label];
                    let pred = model.predict(
                        graph.q.expect("legacy query"),
                        AXIS[usize::from(model.residual && prior(src))],
                    );
                    (
                        (a != "schedule").then_some(pred.price_columns),
                        (a != "expression").then_some(pred.emit_columns),
                    )
                }
            }
        };
        let decision = start.elapsed();
        let term = graph.extract(src, expr, &platform_search_model().costs);
        let extraction = start.elapsed();
        if let Some(heads) = local
            && matches!(arm, "joint" | "sweep")
        {
            sweep = Some(base.unwrap() ^ heads.sweep(&term));
        }
        let model = match sweep {
            Some(col) => order(AXIS[usize::from(col)]),
            None => platform_search_model().clone(),
        };
        let scheduled = start.elapsed();
        let bytes = compile_term_with_schedule(term.a.term(term.r), SHAPE, &model)
            .expect("emit chosen program");
        let elapsed = start.elapsed();
        assert!(elapsed <= WALL, "{} {arm} exceeded {elapsed:?}", src.name);
        let log = json!({"arm":arm,"scope":format!("{scope:?}"),"proof":graph.report,"charged":graph.stats.applications+graph.report.applied(),"ns":elapsed.as_nanos(),"search":search.as_nanos(),"direct":local.is_some(),"prior":base,"inference":((decision-search)+(scheduled-extraction)).as_nanos(),"extract":(extraction-decision).as_nanos(),"emit":(elapsed-scheduled).as_nanos(),
        "applications":graph.stats.applications,"classes":graph.stats.classes,"unions":graph.stats.unions,"stop":format!("{:?}",graph.stats.stop),"expr":expr,"sweep":sweep,"cost":term.dag,"key":term.key(),"bytes":bytes.code.as_bytes().len()});
        Entry {
            t: term,
            model,
            image: bytes.code.as_bytes().to_vec(),
            log,
        }
    }
}

fn held(dir: &Path, mode: SupportMode) {
    let ex = Experiment::open(dir, mode);
    let mut clock = crate::joint::calibrated();
    let sources = flat::fixtures::evaluation()
        .into_iter()
        .map(|(n, _, k)| Source::kernel(n.into(), k))
        .collect::<Vec<_>>();
    let records = values(&dir.join("held.jsonl"));
    let target = dir.join("selected");
    create_dir(&target).unwrap();
    let mut log = File::create_new(dir.join("portfolio.jsonl")).unwrap();
    for arm in ARMS {
        ex.compile(&sources[0], arm);
    }
    let mut rng = super::super::super::Rng(0x74a911);
    for iteration in 0..12 {
        for i in 0..sources.len() {
            let src = &sources[(i + iteration * 5) % sources.len()];
            let old = records.iter().find(|x| x["source"] == src.name).unwrap();
            assert_eq!(old["key"], src.key());
            let mut running = ARMS.to_vec();
            rng.shuffle(&mut running);
            let mut pieces = running
                .iter()
                .map(|&k| (k, ex.compile(src, k)))
                .collect::<BTreeMap<_, _>>();
            let arms = ARMS
                .iter()
                .map(|&label| pieces.remove(label).unwrap())
                .collect::<Vec<_>>();
            for (label, p) in ARMS.iter().copied().zip(&arms) {
                let path = target.join(format!("{}.{label}.bin", src.name));
                if iteration == 0 {
                    std::fs::write(&path, &p.image).unwrap()
                } else {
                    assert!(
                        std::fs::read(path).unwrap() == p.image,
                        "unstable emission {} {label}",
                        src.name
                    );
                }
                let slot = if label == "static" { 2 } else { 3 };
                let expected = &old["compile"][slot];
                for key in ["applications", "unions", "classes"] {
                    assert_eq!(p.log[key], expected[key], "{} {label} {key}", src.name);
                }
                if matches!(label, "learned" | "static") {
                    let base = dir.join(format!("images/{}.{slot}.bin", src.name));
                    assert!(
                        p.image == std::fs::read(base).unwrap(),
                        "baseline drift {} {label}",
                        src.name
                    );
                    assert_eq!(expected["key"], p.t.key());
                } else if let (Some(pc), Some(ec)) =
                    (p.log["expr"].as_bool(), p.log["sweep"].as_bool())
                {
                    let k = PairPlan {
                        price_columns: pc,
                        emit_columns: ec,
                    }
                    .index();
                    let control = &arms[ARMS.len() - 4 + k];
                    assert_eq!(p.t.key(), control.t.key());
                    assert!(
                        p.image == control.image,
                        "decision disagrees with forced corner"
                    );
                }
            }
            let trial = Trial {
                shape: SHAPE,
                seed: 491993 + (iteration * sources.len() + i) as u64,
                rounds: 24,
            };
            let run = clock
                .interleave_portfolio(arms.iter().map(|p| p.t.arm(&p.model)), trial)
                .unwrap();
            let meta = arms.iter().map(|p| &p.log).collect::<Vec<_>>();
            writeln!(log,"{}",json!({"source":src.name,"key":src.key(),"block":iteration,"order":running,"compile":meta,"times":timings(&run)})).unwrap();
        }
        eprintln!("completed held block {iteration}");
    }
}

fn single_joint(dir: &Path, mode: SupportMode, scope: Scope) {
    single_with(dir, Experiment::open(dir, mode), scope);
}
fn single_with(dir: &Path, ex: Experiment, scope: Scope) {
    let block: usize = std::env::var("PF_COMPARE_BLOCK").unwrap().parse().unwrap();
    let mut clock = BenchSession::new();
    let inputs = flat::fixtures::evaluation();
    for shift in 0..=inputs.len() {
        let i = (shift + inputs.len() - 1 + block * 5) % inputs.len();
        let (name, _, k) = &inputs[i];
        let src = Source::kernel(name.to_string(), k.clone());
        let p = ex.compile_in(&src, "joint", scope);
        if shift == 0 {
            continue;
        }
        let path = dir.join(format!("selected/{name}.joint.bin"));
        assert!(p.image == std::fs::read(path).unwrap());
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
            .unwrap();
        let drift = run.sentinel.normalization().get();
        let samples = run.timings[0]
            .samples
            .iter()
            .map(|x| ticks(x.get() / drift))
            .collect::<Vec<_>>();
        println!(
            "{}",
            json!({"source":name,"key":src.key(),"selected":p.t.key(),"ns":p.log["ns"],"applications":p.log["charged"],"stop":p.log["stop"],"samples":samples})
        );
    }
}

// Keep support only for those structural fingerprints that actually
// contributed to a fitted coordinate on the training set. The packed
// exploration query itself must stay unchanged for a paired comparison.
#[derive(Serialize, Deserialize)]
struct Dictionary {
    mask: Query,
    keys: BTreeSet<(usize, u64)>,
}
impl Dictionary {
    fn read(&self, t: pixelflow_ir::Term<'_>) -> (Query, Query) {
        let mut guarded = [0u64; 8];
        let raw = pixelflow_codegen::dag_query::query_with_tokens(t, |i, key, _| {
            if support(self.mask, i) && self.keys.contains(&(i, key)) {
                guarded[i / 64] |= 1 << (i % 64);
            }
        });
        (raw, guarded)
    }
}
fn tokens(dir: &Path) {
    let ex = Experiment::open(dir, SupportMode::Bucket);
    let mut dictionary = Dictionary {
        mask: [0; 8],
        keys: BTreeSet::new(),
    };
    for p in ex.models.values() {
        for col in [p.expr, p.sweep] {
            for (m, w) in dictionary.mask.iter_mut().zip(col.bits) {
                *m |= w;
            }
        }
    }
    let inputs = training();
    let data = values(&dir.join("corners.jsonl"));
    let mut file = File::create_new(dir.join("tokens.jsonl")).unwrap();
    let mut capture = |s: &Source, split: &str, dict: &mut Dictionary| {
        let t = s.a.term(s.r);
        let raw = pixelflow_codegen::dag_query::query_with_tokens(t, |i, key, n| {
            if support(dict.mask, i) {
                if split == "train" {
                    dict.keys.insert((i, key));
                }
                let operands = n
                    .children()
                    .map(|c| format!("{:?}", c.get()))
                    .collect::<Vec<_>>();
                writeln!(file,"{}",json!({"source":s.name,"split":split,"bit":i,"fingerprint":key,"node":format!("{:?}",n.get()),"children":operands,"seen":dict.keys.contains(&(i,key))})).unwrap();
            }
        });
        assert_eq!(raw, query(t));
        let (_, guarded) = dict.read(t);
        if split == "train" {
            for (a, b) in ex.models.values().flat_map(|m| {
                [
                    (m.expr.score(raw), m.expr.score(guarded)),
                    (m.sweep.score(raw), m.sweep.score(guarded)),
                ]
            }) {
                assert_eq!(a, b, "training score changed");
            }
        }
        raw
    };
    let mut seen = BTreeSet::new();
    for s in inputs {
        if !seen.insert(s.key()) {
            eprintln!("duplicate training key {}", s.name);
            continue;
        }
        let event = data
            .iter()
            .find(|v| v["key"] == s.key())
            .expect("unrecorded training input");
        assert_eq!(event["q"], json!(capture(&s, "train", &mut dictionary)));
    }
    assert_eq!(data.len(), seen.len());
    save(dir, "dictionary.json", &dictionary);
    let frozen = dictionary.keys.clone();
    for (name, _, kernel) in flat::fixtures::evaluation() {
        capture(
            &Source::kernel(name.into(), kernel),
            "test",
            &mut dictionary,
        );
    }
    assert_eq!(dictionary.keys, frozen);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn price_axis_moves_real_root_and_replays_full_cost() {
        let mut g = EGraph::new();
        let x = g.add(ENode::Var(0));
        let y = g.add(ENode::Var(1));
        let two = g.add(ENode::constant(2.));
        let f = g.add(ENode::apply(OpKind::MulAdd, &[two, x, y]));
        let twice = g.add(ENode::apply(OpKind::Add, &[x, x]));
        let a = g.add(ENode::apply(OpKind::Add, &[twice, y]));
        let root = g.union(f, a);
        g.rebuild();
        let mut base = CostModel::zero();
        base.set_cost(OpKind::Add, 4);
        base.set_cost(OpKind::MulAdd, 6);
        for (columns, expected) in [(false, OpKind::MulAdd), (true, OpKind::Add)] {
            let prices = Tariff {
                base: &base,
                visits: visits(AXIS[usize::from(columns)]),
            };
            let (m, p) = witness::extract_under(&g, root, &prices, SHAPE, witness::Ties::Insertion);
            let actual = witness::cost_if_well_founded(&g, root, &m, &prices, SHAPE).unwrap();
            assert_eq!(p.dag, actual.dag);
            assert_eq!(p.tree, actual.tree);
            let chosen = g
                .nodes(g.find(root))
                .nth(m[g.find(root).index()].unwrap())
                .unwrap();
            assert_eq!(chosen.op(), Some(expected));
        }
    }
    #[test]
    fn only_a_joint_flip_improves_this_program() {
        let loss = [50, 60, 60, 0];
        let a = Sample {
            name: "pair".into(),
            q: [0; 8],
            baseline: false,
            loss,
            periods: [loss; 2],
        };
        let steps = fit_joint(&[a], Origin::Absolute, Credit::Joint);
        assert_eq!(steps.len(), 2);
        assert_eq!(steps[1].gain, 50);
        assert_eq!(steps[1].policy.predict([0; 8], SweepOrder::Rows).index(), 3);
        assert_eq!(steps[1].transition.unwrap().0, (0, Some(1)));
    }
    #[test]
    fn unobserved_fingerprint_cannot_claim_known_support() {
        let k = Kernel::x().add(&Kernel::y());
        let mut dict = Dictionary {
            mask: [u64::MAX; 8],
            keys: BTreeSet::new(),
        };
        let raw = pixelflow_codegen::dag_query::query_with_tokens(k.term(), |i, h, _| {
            dict.keys.insert((i, h));
        });
        assert_eq!(dict.read(k.term()), (raw, raw));
        dict.keys = dict.keys.into_iter().map(|(i, h)| (i, h ^ 1)).collect();
        assert_eq!(dict.read(k.term()), (raw, [0; 8]));
    }
}
