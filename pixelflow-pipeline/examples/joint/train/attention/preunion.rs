//! A matched treatment is one bound rewrite before its first union. Both
//! continuations begin with the same immutable expression, legal frontier,
//! target and allowance. Only the chosen action changes availability.
//! The query is ordered structure and budget. IDs are for replay only.
mod force;
pub(in crate::joint::train::attention) mod joint_sweep;
mod path_experiment;
use super::*;
use crate::joint::flat;
use pixelflow_codegen::dag_query::query;
use pixelflow_ir::{ExprArena, ExprId, Kernel, OpKind};
use pixelflow_pipeline::{global_refinement::ProductionBaseline, jit_bench::BenchSession};
use pixelflow_search::{
    egraph::native::{BoundEdit, Budget, Disposition, ENode, KeepJournal, RewriteTarget, RuleSet},
    runtime::seed_with_witness,
};
use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};

const CAP: u64 = 768;
const WALL: Duration = Duration::from_millis(150);
const SHAPE: pixelflow_ir::LatticeShape = flat::SHAPE;
struct Source {
    name: String,
    a: ExprArena,
    r: ExprId,
}
impl Source {
    fn kernel(name: String, k: Kernel) -> Self {
        let mut a = ExprArena::new();
        let r = a.splice_term(k.term());
        assert!(a.buffers().is_empty(), "unbound buffers in {name}");
        Self { name, a, r }
    }
    fn key(&self) -> u64 {
        self.a.term(self.r).key().bits()
    }
}

#[derive(Serialize, Deserialize)]
struct Head {
    labels: Vec<String>,
    columns: Vec<Column>,
    live: Vec<bool>,
}
impl Head {
    fn rank(&self, i: usize, q: Query) -> u8 {
        if !self.live[i] {
            1
        } else if self.columns[i].score(q) {
            0
        } else {
            2
        }
    }
}
fn symbol(n: &ENode) -> u64 {
    if let ENode::Var(v) = n {
        return 256 + u64::from(*v);
    }
    if let Some(x) = n.as_f32() {
        return 1024 + u64::from(x.to_bits());
    }
    n.op()
        .map_or(512, |op| u64::from(op.marshal().to_bytes()[0]))
}
fn fold(a: u64, b: u64) -> u64 {
    (a.rotate_left(17) ^ b).wrapping_mul(0x9e3779b97f4a7c15)
}
struct Frontier {
    q: Query,
    before: String,
    after: String,
}
// Extend the shared DAG query with the actual local operands, in port
// order, and the edit's hash-consed replacement. Never hash arena IDs
// into a learned feature. Both occurrences of a shared input are visible.
enum CaptureMode {
    Evidence,
    Rank,
}
fn frontier(mut q: Query, b: &BoundEdit<'_>, audit: CaptureMode) -> Frontier {
    let g = b.graph;
    let p = g.predict_rewrite(b.action, &mut Default::default());
    let base = p.base_classes;
    let representative = |id: pixelflow_search::egraph::native::EClassId| {
        if id.index() < base {
            g.nodes(g.find(id)).next().expect("operand")
        } else {
            &p.minted[id.index() - base]
        }
    };
    let mut bits = [0u64; 3];
    let mut encode = |n: &ENode, axis: usize| {
        let op = symbol(n);
        let mut put = |v: u64| {
            let k = fold(29, v);
            bits[axis] |= 1u64 << (k >> 58)
        };
        put(op);
        for (port, &id) in n.children_slice().iter().enumerate() {
            let child = representative(id);
            let path = fold(fold(op, port as u64), symbol(child));
            put(path);
            for (j, &c) in child.children_slice().iter().enumerate() {
                put(fold(fold(path, j as u64), symbol(representative(c))));
            }
        }
    };
    encode(b.member, 0);
    let root = p.root.expect("paired rule declined its typed replacement");
    encode(representative(root), 1);
    for n in &p.minted {
        encode(n, 2);
    }
    q[4] = bits[0];
    q[5] = bits[0] ^ bits[1];
    q[6] = bits[2];
    q[7] = b.remaining;
    let (before, after) = if matches!(audit, CaptureMode::Evidence) {
        (
            format!("{:?} {:?}", b.target, b.member),
            format!("{:?} {p:?}", b.action),
        )
    } else {
        (String::new(), String::new())
    };
    Frontier { q, before, after }
}

#[derive(Clone, Copy)]
enum Assignment {
    With,
    Without,
}
#[derive(Default)]
struct Capture {
    first: Option<Frontier>,
    seen: usize,
    binding: Option<String>,
}
#[derive(Clone)]
enum Arm {
    Stock,
    Neutral,
    Intervention(RewriteTarget, Assignment, Arc<Mutex<Capture>>),
    Learned(Arc<Head>),
    Direct(Arc<joint_sweep::direct::Rank>),
}
impl Arm {
    fn order(&self, src: Query, b: BoundEdit<'_>) -> Disposition {
        match self {
            Self::Stock | Self::Direct(_) => {
                unreachable!("this policy has no sketch")
            }
            Self::Neutral => Disposition::Rank(1),
            Self::Intervention(t, arm, trace) => {
                if t.rule_idx == b.target.rule_idx && t.tag == b.target.tag {
                    let mut c = trace.lock().expect("training capture");
                    let binding = format!("{:?}", b.action);
                    if let Some(original) = &c.binding
                        && *original != binding
                    {
                        return Disposition::Rank(1);
                    }
                    if c.seen == 0 {
                        c.binding = Some(binding);
                        assert_eq!(*t, b.target, "seed action drift");
                        assert_eq!(b.remaining, CAP, "intervention must precede first union");
                        c.first = Some(frontier(src, &b, CaptureMode::Evidence));
                    }
                    c.seen += 1;
                    return match arm {
                        Assignment::With => Disposition::Rank(0),
                        Assignment::Without => Disposition::Withhold,
                    };
                }
                Disposition::Rank(1)
            }
            Self::Learned(head) => {
                let i = b.target.rule_idx.get();
                if !head.live[i] {
                    return Disposition::Rank(1);
                }
                Disposition::Rank(head.rank(i, frontier(src, &b, CaptureMode::Rank).q))
            }
        }
    }
}
struct Product {
    a: ExprArena,
    r: ExprId,
    log: Value,
    image: Vec<u8>,
}
fn optimizer() -> pixelflow_search::egraph::native::Optimizer {
    ProductionBaseline::optimizer(SHAPE).budget(Budget::Applications(CAP))
}
fn select(src: &Source, arm: Arm) -> Product {
    select_with(src, arm, None)
}
fn select_with(src: &Source, arm: Arm, replay: Option<&path_experiment::Run>) -> Product {
    let start = Instant::now();
    let term = src.a.term(src.r);
    let mut opt = optimizer();
    let cap = replay.map_or(CAP, |run| run.cap);
    if let Some(run) = replay {
        assert!(matches!(arm, Arm::Stock), "multiple ranking paths");
        opt = opt.model(&run.model).budget(Budget::Applications(cap));
    }
    let audit = matches!(arm, Arm::Intervention(..)) || replay.is_some_and(|run| run.audit);
    if audit {
        opt = opt.observe(Some(Box::new(KeepJournal)))
    }
    let (mut g, seed) = seed_with_witness(term, &opt).expect("production seed");
    if !matches!(arm, Arm::Stock) {
        let src_q = if matches!(arm, Arm::Neutral) {
            [0; 8]
        } else {
            query(term)
        };
        let policy = arm.clone();
        g.rank_bound_edits(move |b| policy.order(src_q, b));
    }
    let search_start = Instant::now();
    opt = opt.hard_ceiling(
        WALL.checked_sub(start.elapsed())
            .expect("setup exceeded compile budget"),
    );
    let stats = opt.saturate_term(&mut g);
    let search_ns = search_start.elapsed().as_nanos();
    assert!(stats.applications <= cap);
    assert_eq!(stats.limits.applications, Some(cap));
    let ex = Instant::now();
    let selected = opt.extract(&g, seed.root, stats);
    let (a, r) = selected.to_arena(&g, seed.root);
    let (a, r) = a.relink(r, src.a.buffers(), src.a.uniforms());
    let (a, r) = pixelflow_ir::passes::lower_dwrt_owned(&a, r).expect("lowering");
    let extract_ns = ex.elapsed().as_nanos();
    let emit = Instant::now();
    let bytes = pixelflow_codegen::jit_cache::FrameImages::new(None)
        .profile_extracted(a.term(r), SHAPE)
        .expect("native emission");
    let elapsed = start.elapsed();
    let emit_ns = emit.elapsed().as_nanos();
    assert!(
        elapsed <= WALL,
        "{} compile missed wall budget {elapsed:?}",
        src.name
    );
    let stats = &selected.stats;
    let mut log = json!({"key":a.term(r).key().bits(),"ns":elapsed.as_nanos(),"search":search_ns,"extract":extract_ns,"emit":emit_ns,
        "applications":stats.applications,"unions":stats.unions,"classes":stats.classes,"stop":format!("{:?}",stats.stop),"bytes":bytes.code.as_bytes().len()});
    if audit {
        let journal = g.journal();
        let mut order = Vec::new();
        for (_, app) in journal.applications() {
            order.push((app.rule_idx.get(), app.match_root.index(), app.changed()));
        }
        if let Arm::Intervention(t, Assignment::With, _) = arm {
            let first = order.first().expect("forced rewrite was never admitted");
            assert_eq!(
                (first.0, first.1),
                (t.rule_idx.get(), t.class_id.index()),
                "wrong first action"
            );
        }
        log["path"] = json!(order);
    }
    Product {
        a,
        r,
        log,
        image: bytes.code.as_bytes().to_vec(),
    }
}
// The ordered rule IDs determine both the target of a training row and
// the alternatives reachable in each of its measured continuations.
fn study_version() -> &'static str {
    static VERSION: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    VERSION.get_or_init(|| format!("pixel64-v2/{}", RuleSet::runtime().fingerprint()))
}

fn roster() -> (Vec<String>, BTreeSet<usize>) {
    let rules = RuleSet::runtime();
    let mut paired = BTreeSet::new();
    let labels = rules
        .indices()
        .map(|i| {
            let rule = rules.rule(i);
            if rule.lhs_template(&mut ExprArena::new()).is_some()
                && rule.rhs_template(&mut ExprArena::new()).is_some()
            {
                paired.insert(i.get());
            }
            rules.label_of(i.get()).expect("rule label")
        })
        .collect();
    (labels, paired)
}
fn fixtures() -> Vec<(Source, RewriteTarget)> {
    let rules = RuleSet::runtime();
    let mut out = vec![];
    for context in 0..3 {
        for idx in rules.indices() {
            let rule = rules.rule(idx);
            let mut a = ExprArena::new();
            let (Some(lhs), Some(_)) = (
                rule.lhs_template(&mut a),
                rule.rhs_template(&mut ExprArena::new()),
            ) else {
                continue;
            };
            let name = rules.label_of(idx.get()).expect("label");
            let scale = a.push_const(0.0078125);
            let mut subs = vec![];
            for i in 0..4 {
                let var = a.push_var(i % 2);
                let v = a.push_binary(OpKind::Mul, var, scale);
                let bias = a.push_const(0.125 * (i as f32 + 1.0));
                let value = a.push_binary(OpKind::Add, v, bias);
                // Supply actual witnesses for the domain predicates. The
                // normal matcher still checks every proposed seed below.
                let value = match (name.as_str(), i) {
                    ("square-sqrt" | "power-nested" | "power-of-sqrt", 0) => {
                        a.push_unary(OpKind::Abs, value)
                    }
                    ("sqrt-power" | "power-even-root", 1) => a.push_const(4.),
                    ("constant-divisor", 1) => a.push_const(3.),
                    _ => value,
                };
                subs.push((i, value));
            }
            let r = a.substitute_vars_with(lhs, &subs);
            let x = subs[0].1;
            let y = subs[1].1;
            let r = match context {
                0 => r,
                1 => {
                    let left = a.push_binary(OpKind::Mul, r, x);
                    a.push_binary(OpKind::Add, left, r)
                }
                2 => {
                    let left = a.push_binary(OpKind::Add, y, r);
                    let bound = a.push_const(0.37);
                    let guard = a.push_binary(OpKind::Lt, x, bound);
                    a.push_ternary(OpKind::If, guard, left, r)
                }
                _ => unreachable!(),
            };
            let src = Source {
                name: format!("pattern/{context}/{name}"),
                a,
                r,
            };
            let (g, seed) = seed_with_witness(src.a.term(r), &optimizer()).expect("seed pattern");
            let focus = if context == 0 {
                seed.root
            } else {
                *seed
                    .entries
                    .iter()
                    .find(|(c, _, _)| *c == seed.root)
                    .expect("outer context")
                    .2
                    .children_slice()
                    .last()
                    .expect("matched input")
            };
            let target = g
                .find_rewrite_matches()
                .into_iter()
                .find(|t| t.rule_idx == idx && g.find(t.class_id) == g.find(focus))
                .unwrap_or_else(|| panic!("no seed root for {name} {:?}", src.a.at(r)));
            out.push((src, target));
        }
    }
    assert_eq!(out.len(), 3 * roster().1.len());
    out
}
fn ticks(n: f64) -> u64 {
    assert!(n.is_finite() && n > 0.0 && n < 1e10);
    (n * 1_000_000.0).round() as u64
}
fn time(clock: &mut BenchSession, p: &[Product], seed: u64, rounds: usize) -> Value {
    let run = clock
        .interleave_lattice(p.iter().map(|p| (&p.a, p.r)), SHAPE, seed, rounds)
        .expect("native timing");
    let per=run.timings.iter().map(|t|{
        json!({"same":t.identical_to,"samples":t.samples.iter().map(|x|ticks(x.get())).collect::<Vec<_>>(),
            "bytes":t.bytes,"different":t.num.changed_outputs,"nonfinite":t.num.nonfinite_mismatches,
            "max_abs":t.num.max_abs})
    }).collect::<Vec<_>>();
    json!({"timings":per,"drift":run.sentinel.normalization().get(),"reps":run.reps,"source_nonfinite":run.source_nonfinite})
}
struct Collector {
    clock: BenchSession,
    out: File,
    n: usize,
    labels: Vec<String>,
}
impl Collector {
    fn compare(&mut self, src: &Source, target: RewriteTarget) {
        let i = target.rule_idx.get();
        let trial = |arm| {
            let seen = Arc::new(Mutex::new(Capture::default()));
            let p = select(src, Arm::Intervention(target, arm, Arc::clone(&seen)));
            let mut c = seen.lock().expect("capture");
            (
                p,
                c.first.take().expect("missing match before union"),
                c.seen,
            )
        };
        let (without, a, masked) = trial(Assignment::Without);
        let (with, b, seen) = trial(Assignment::With);
        assert_eq!(
            (&a.before, &a.after, a.q),
            (&b.before, &b.after, b.q),
            "different starting edits"
        );
        let pair = [without, with];
        let timing = time(&mut self.clock, &pair, 1300 + self.n as u64, 24);
        let event = json!({"version":study_version(),"source":src.name,"source_key":src.key(),"rule":self.labels[i],"i":i,"query":a.q,
      "before":a.before,"after":a.after,"withheld":masked,"available":seen,
      "without":pair[0].log,"with":pair[1].log,"time":timing});
        writeln!(self.out, "{event}").expect("write trial");
        self.n += 1;
        if self.n.is_multiple_of(20) {
            eprintln!("measured {} {}", self.n, src.name);
        }
    }
}
fn collect(dir: &Path) {
    let (labels, _) = roster();
    let mut lab = Collector {
        clock: crate::joint::calibrated(),
        out: File::create_new(dir.join("forks.jsonl")).unwrap(),
        n: 0,
        labels,
    };
    training_targets(|src, t| lab.compare(src, t));
    writeln!(File::create_new(dir.join("complete")).unwrap(), "{}", lab.n).unwrap();
}

fn training_targets(mut visit: impl FnMut(&Source, RewriteTarget)) {
    let (_, paired) = roster();
    let controls = fixtures();
    for (src, target) in &controls {
        visit(src, *target)
    }
    eprintln!("covered {} paired controls", controls.len());
    let mut inputs = flat::Suite::new().cases;
    for name in [
        "cosine_palette",
        "smooth_min_scene",
        "mandelbrot_distance",
        "star_sdf",
    ] {
        let k = pixelflow_pipeline::shader_bench::pixel_shader_64(name).expect("training fixture");
        inputs.push((name.into(), k));
    }
    for (name, k) in inputs {
        let src = Source::kernel(name, k);
        let (g, _) = seed_with_witness(src.a.term(src.r), &optimizer()).expect("seed real kernel");
        let mut by_rule = BTreeMap::<usize, Vec<RewriteTarget>>::new();
        for t in g.find_rewrite_matches() {
            let i = t.rule_idx.get();
            if paired.contains(&i) {
                by_rule.entry(i).or_default().push(t);
            }
        }
        eprintln!("training {}: {} eligible rules", src.name, by_rule.len());
        for ts in by_rule.values() {
            for k in 0..ts.len().min(6) {
                visit(&src, ts[k * ts.len() / ts.len().min(6)]);
            }
        }
    }
}

pub fn run(mode: &str, dir: &Path) {
    match mode {
        mode if mode.starts_with("paths-") => path_experiment::run(mode, dir),
        mode if mode.starts_with("direct-") || mode.starts_with("rows-") => {
            joint_sweep::direct::run(mode, dir)
        }
        mode if mode.starts_with("joint-") => joint_sweep::run(mode, dir),
        "force" | "confirm" | "sweeps" => force::run(dir, mode),
        "collect" => collect(dir),
        "fit" => fit(dir, Weighting::Raw),
        "fit-balanced" => fit(dir, Weighting::PerKernel),
        "eval" => eval(dir),
        "single" => single(dir),
        "probe" => {
            let a = fixtures();
            eprintln!("patterns {}", a.len());
            let p = select(&a[0].0, Arm::Neutral);
            eprintln!("{}", p.log);
        }
        _ => panic!("unknown preunion mode {mode}"),
    }
}
// Negative loss derivative of the measured pair. Convert clock readings
// once at the boundary. Every operation in the fit is integral or Boolean.
fn preference(event: &Value) -> i64 {
    let t = event["time"]["timings"].as_array().expect("paired timing");
    assert_eq!(t.len(), 2);
    if t[1]["same"] == 0 {
        return 0;
    }
    let samples = |i: usize| t[i]["samples"].as_array().expect("samples");
    assert_eq!(samples(0).len(), samples(1).len());
    let mut diff: Vec<i64> = samples(0)
        .iter()
        .zip(samples(1))
        .map(|(no, yes)| {
            no.as_i64()
                .expect("integer clock")
                .checked_sub(yes.as_i64().expect("integer clock"))
                .expect("timing difference")
        })
        .collect();
    assert_eq!(diff.len(), 24);
    diff.sort_unstable();
    diff[11].midpoint(diff[12])
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Weighting {
    Raw,
    PerKernel,
}
impl Weighting {
    // One billion integer units of mass per nonzero group. Keep every
    // distinguishable pair, including observations below half a unit.
    fn weight(self, gain: i64, total: i64) -> i64 {
        if gain == 0 || self == Self::Raw {
            return gain;
        }
        assert!(total >= gain.abs());
        let mass =
            (i128::from(gain.abs()) * 1_000_000_000 + i128::from(total) / 2) / i128::from(total);
        gain.signum() * i64::try_from(mass.max(1)).unwrap()
    }
}
fn group(event: &Value) -> &str {
    let name = event["source"].as_str().unwrap();
    if name.starts_with("pattern/") {
        name.splitn(3, '/').nth(2).expect("rule pattern")
    } else {
        name
    }
}

fn fit(dir: &Path, weighting: Weighting) {
    let data = values(&dir.join("forks.jsonl"));
    assert_eq!(
        data.len(),
        read_to_string(dir.join("complete"))
            .unwrap()
            .trim()
            .parse::<usize>()
            .unwrap()
    );
    let (labels, paired) = roster();
    let mut q = vec![];
    let mut factors = vec![];
    let mut covered = BTreeSet::new();
    let mut live = vec![false; labels.len()];
    let mut baseline = vec![0i64; labels.len()];
    let mut totals = BTreeMap::new();
    for e in &data {
        assert_eq!(e["version"], study_version(), "stale training observations");
        let v = totals.entry(group(e)).or_insert(0i64);
        *v = v.checked_add(preference(e).abs()).unwrap();
    }
    let mut weights = File::create_new(dir.join("weights.jsonl")).unwrap();
    for event in &data {
        let i = event["i"].as_u64().unwrap() as usize;
        assert_eq!(event["rule"], labels[i]);
        assert!(paired.contains(&i));
        covered.insert(i);
        let raw = preference(event);
        let name = group(event);
        let gain = weighting.weight(raw, totals[name]);
        writeln!(weights,"{}",json!({"source":event["source"],"rule":labels[i],"group":name,"raw":raw,"mass":totals[name],"weight":gain})).unwrap();
        if gain == 0 {
            continue;
        }
        baseline[i] = baseline[i].checked_add(gain).expect("total gain overflow");
        live[i] = true;
        factors.push(Factor {
            case: q.len(),
            x: i,
            y: None,
            bad: if gain > 0 { 1 } else { 2 },
            weight: gain.abs(),
        });
        q.push(serde_json::from_value::<Query>(event["query"].clone()).unwrap());
    }
    assert_eq!(covered, paired, "missing training intervention");
    assert!(!factors.is_empty(), "no distinguishable programs");
    let mut head = Head {
        labels,
        columns: vec![Column::default(); live.len()],
        live,
    };
    let mut log = File::create_new(dir.join("updates.jsonl")).unwrap();
    let basis = queries(&q);
    let supports = Supports::new(&basis, Objective::Pullback);
    let prices = Prices::default();
    let mut forward = Parity::zero(head.labels.len(), &basis, prices);
    let mut backward = Pullback::new(&supports, head.labels.len(), &factors, prices);
    let start = loss(&factors, forward.result());
    let mut count = 0;
    while let Some(((row, other), bit, gain)) = backward.step(&factors, forward.result()) {
        assert_eq!(other, None);
        let before = loss(&factors, forward.result());
        head.columns[row].flip(bit);
        forward.toggle(&[(row, bit)]);
        let after = loss(&factors, forward.result());
        assert_eq!(before - after, gain);
        assert!(gain > 0);
        writeln!(
            log,
            "{}",
            json!({"label":head.labels[row],"bit":bit,"gain":gain,"before":before,"after":after})
        )
        .unwrap();
        count += 1;
    }
    for factor in &factors {
        assert_eq!(
            head.columns[factor.x].score(q[factor.case]),
            forward.result().at(factor.x, factor.case),
            "inference differs from packed fit"
        );
    }
    let end = loss(&factors, forward.result());
    let static_loss: i64 = factors
        .iter()
        .filter(|f| f.at(usize::from(baseline[f.x] > 0)))
        .map(|f| f.weight)
        .sum();
    let summary = json!({"cases":data.len(),"distinct_labels":q.len(),"loss_start":start,"loss_end":end,"static_loss":static_loss,
        "updates":count,"live_rules":head.live.iter().filter(|x|**x).count(),"paired":paired.len()});
    eprintln!("{summary}");
    writeln!(File::create_new(dir.join("fit.json")).unwrap(), "{summary}").unwrap();
    serde_json::to_writer(File::create_new(dir.join("head.json")).unwrap(), &head).unwrap();
    for (col, &score) in head.columns.iter_mut().zip(&baseline) {
        *col = Column {
            bias: score > 0,
            ..Column::default()
        };
    }
    serde_json::to_writer(File::create_new(dir.join("prior.json")).unwrap(), &head).unwrap();
}
fn eval(dir: &Path) {
    let labels = roster().0;
    let load = |file: &str| {
        let h: Head = serde_json::from_str(&read_to_string(dir.join(file)).unwrap()).unwrap();
        assert_eq!(h.labels, labels);
        assert_eq!(h.live.len(), labels.len());
        assert_eq!(h.columns.len(), labels.len());
        Arm::Learned(Arc::new(h))
    };
    let arms = [
        Arm::Stock,
        Arm::Neutral,
        load("prior.json"),
        load("head.json"),
    ];
    let training = values(&dir.join("forks.jsonl"))
        .into_iter()
        .map(|v| v["source_key"].as_u64().unwrap())
        .collect::<BTreeSet<_>>();
    let mut clock = crate::joint::calibrated();
    let mut log = File::create_new(dir.join("held.jsonl")).unwrap();
    create_dir(dir.join("images")).expect("new images");
    let mut sources = vec![];
    for (name, _, k) in flat::fixtures::evaluation() {
        let src = Source::kernel(name.into(), k);
        assert!(!training.contains(&src.key()), "training overlap {name}");
        sources.push(src);
    }
    // Same fixed ceiling. Warm one complete cycle of all policies.
    for mode in &arms {
        select(&sources[0], mode.clone());
    }
    for iteration in 0..8 {
        for j in 0..sources.len() {
            let i = (j + 5 * iteration) % sources.len();
            let src = &sources[i];
            let mut products = vec![];
            let mut order = vec![];
            for pos in 0..arms.len() {
                let arm = (i + iteration + pos) % arms.len();
                order.push(arm);
                products.push(select(src, arms[arm].clone()));
            }
            let shift = order[0];
            products.rotate_right(shift);
            for (k, p) in products.iter().enumerate() {
                let file = dir.join("images").join(format!("{}.{k}.bin", src.name));
                if iteration == 0 {
                    std::fs::write(file, &p.image).expect("write machine image")
                } else {
                    assert!(
                        std::fs::read(file).expect("read machine image") == p.image,
                        "non-repeatable emission"
                    );
                }
            }
            let time = time(
                &mut clock,
                &products,
                7000 + (iteration * sources.len() + i) as u64,
                32,
            );
            let meta = products.iter().map(|p| &p.log).collect::<Vec<_>>();
            writeln!(log,"{}",json!({"source":src.name,"key":src.key(),"iteration":iteration,"order":order,"compile":meta,"time":time})).unwrap();
        }
        eprintln!("completed block {iteration}");
    }
}

// Pair native runs across two separately linked compiler revisions. Use
// raw nanoseconds, since clock normalization is local to one process.
fn single(dir: &Path) {
    let h: Head = serde_json::from_str(&read_to_string(dir.join("head.json")).unwrap()).unwrap();
    assert_eq!(h.labels, roster().0);
    let arm = Arm::Learned(Arc::new(h));
    let block: usize = std::env::var("PF_COMPARE_BLOCK").unwrap().parse().unwrap();
    let mut clock = BenchSession::new();
    let src = flat::fixtures::evaluation();
    for shift in 0..=src.len() {
        let i = (shift + src.len() - 1 + block * 5) % src.len();
        let (name, _, k) = &src[i];
        let case = Source::kernel(name.to_string(), k.clone());
        let p = select(&case, arm.clone());
        if shift == 0 {
            continue;
        }
        let image = std::fs::read(dir.join("images").join(format!("{name}.3.bin")))
            .expect("missing learned image");
        assert!(image == p.image, "separate launch changed image");
        let run = clock
            .interleave_lattice([(&p.a, p.r)], SHAPE, 9200 + (block * 12 + i) as u64, 32)
            .expect("timing");
        let drift = run.sentinel.normalization().get();
        let samples = run.timings[0]
            .samples
            .iter()
            .map(|s| ticks(s.get() / drift))
            .collect::<Vec<_>>();
        println!(
            "{}",
            json!({"source":name,"key":case.key(),"selected":p.log["key"],"ns":p.log["ns"],
            "applications":p.log["applications"],"stop":p.log["stop"],"samples":samples})
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn per_kernel_weight_preserves_direction_and_excludes_ties() {
        let w = Weighting::PerKernel;
        assert_eq!(w.weight(0, 0), 0);
        assert_eq!(w.weight(2, 8), 250_000_000);
        assert_eq!(w.weight(-6, 8), -750_000_000);
        assert_eq!(w.weight(-1, i64::MAX), -1);
        assert_eq!(Weighting::Raw.weight(-123, 999), -123);
        assert_eq!(group(&json!({"source":"pattern/1/rule/a"})), "rule/a");
    }

    #[test]
    fn timing_sign_is_independent_of_pixel_identity() {
        let pair = |same, with| {
            json!({"time":{"timings":[
                {"same":0,"samples":vec![50;24]},
                {"same":same,"different":4096,"samples":vec![with;24]}
            ]}})
        };
        assert_eq!(preference(&pair(1, 46)), 4);
        assert_eq!(preference(&pair(1, 58)), -8);
        assert_eq!(preference(&pair(0, 46)), 0);
    }

    #[test]
    fn every_paired_declaration_reaches_all_three_training_contexts() {
        let (_, paired) = roster();
        let mut counts = BTreeMap::new();
        for (_, t) in fixtures() {
            *counts.entry(t.rule_idx.get()).or_insert(0) += 1;
        }
        assert_eq!(counts, paired.into_iter().map(|row| (row, 3)).collect());
    }
}
