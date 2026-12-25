//! Small causal control. Force the two legal FMA bindings at one snapshot,
//! finish extraction, measure, fit the row and recompile from the source.
#[path = "support/lattice_fixtures.rs"]
mod fixtures;
use pixelflow_ir::{ExprArena, ExprId, Kernel, LatticeShape};
use pixelflow_pipeline::{
    decision_credit::binding_credit, global_refinement::ProductionBaseline, jit_bench::BenchSession,
};
use pixelflow_search::{
    egraph::{
        decision::{SearchModel, binding},
        native::{ApplicationRecord, Budget, KeepJournal, RuleSet, Vocabulary, insert},
    },
    math::fusion::FmaFusion,
};

struct Run {
    output: (ExprArena, ExprId),
    record: ApplicationRecord,
    count: u64,
}
impl Run {
    fn choice(&self) -> &binding::Selection {
        self.record
            .binding
            .as_deref()
            .expect("missing committed binding")
    }
    fn key(&self) -> u64 {
        self.output.0.term(self.output.1).key().bits()
    }
}
fn compile(k: &Kernel, shape: LatticeShape, model: &SearchModel) -> Run {
    let mut opt = ProductionBaseline::optimizer(shape)
        .model(model)
        .rules(RuleSet::new(vec![FmaFusion::new()]))
        .budget(Budget::Applications(1))
        .observe(Some(Box::new(KeepJournal)));
    let mut g = opt.egraph();
    g.record_binding_choices();
    let root = insert(k.term(), &mut g, Vocabulary::Runtime).expect("insert expression");
    let selected = opt.run(&mut g, root);
    let count = g.application_count();
    assert_eq!(count, 1, "fork must spend one application");
    let journal = g.journal();
    assert_eq!(journal.recorded_count(), 1);
    let (id, record) = journal.applications().next().expect("application");
    assert_eq!(id.as_u64(), 0);
    assert!(
        record.changed(),
        "the committed rewrite must change the partition"
    );
    let output = selected.to_arena(&g, root);
    Run {
        output,
        record: record.clone(),
        count,
    }
}
fn ticks(ns: f64) -> u64 {
    let value = (ns * 1e6).round();
    assert!(
        value.is_finite() && value >= 1. && value < u64::MAX as f64,
        "unusable time"
    );
    value as u64
}
fn single_site() {
    let (x, y) = (Kernel::x(), Kernel::y());
    let ab = x.mul(&y);
    let cd = x.add(&Kernel::from(3.)).mul(&y.add(&Kernel::from(2.)));
    let k = ab.add(&cd).mul(&ab);
    let shape = LatticeShape::new([64, 64]);
    let mut base = pixelflow_codegen::platform_search_model().clone();
    base.exploration.binding = binding::Weights::ZERO;
    let later = base
        .reweighted([(("exploration.binding", "from_end"), 1)])
        .expect("binding schedule");
    let forks = [compile(&k, shape, &base), compile(&k, shape, &later)];
    let [a, b] = &forks;
    assert_eq!(a.record.rule, b.record.rule);
    assert_eq!(a.record.match_root, b.record.match_root);
    assert_eq!(a.record.step, b.record.step);
    assert_eq!([a.choice().chosen, b.choice().chosen], [0, 1]);
    for run in &forks {
        println!(
            "commit rule={:?} step={} applications={} class={} tag={} choice={} term={:016x} unions={} minted={} inputs={:?}",
            run.record.rule,
            run.record.step,
            run.count,
            run.record.match_root.index(),
            run.choice().tag,
            run.choice().chosen,
            run.key(),
            run.record.unions,
            run.record.minted_count(),
            run.choice().alternatives
        );
    }
    let mut clock = BenchSession::new();
    let run = clock
        .interleave_lattice(
            forks.iter().map(|r| (&r.output.0, r.output.1)),
            shape,
            239,
            96,
        )
        .expect("native measurement");
    let timings = &run.timings;
    println!(
        "reps={} identical={} changed_outputs={}",
        run.reps,
        timings[1].identical_to == 0,
        timings[1].num.changed_outputs
    );
    if timings[1].identical_to == 0 {
        println!("No distinguishable native intervention. No weight update.");
        return;
    }
    for t in timings {
        println!(
            "native bytes={} samples_ns_per_output={:?}",
            t.bytes,
            t.samples.iter().map(|s| s.get()).collect::<Vec<_>>()
        );
    }
    let train = [0, 1].map(|i| timings[i].summarize(..48).0);
    let gradient = binding_credit([(a.choice(), ticks(train[0])), (b.choice(), ticks(train[1]))]);
    let table = binding::COLUMNS.iter().copied().zip(gradient);
    println!(
        "training_ns={train:?} gradient_x4_fs={:?}",
        table.clone().collect::<Vec<_>>()
    );
    // A projected sign step in the nonnegative coefficient table.
    let learned = base
        .reweighted(table.map(|(key, g)| (("exploration.binding", key), u32::from(g < 0))))
        .expect("registered coefficient");
    let replay = compile(&k, shape, &learned);
    let winner = usize::from(train[1] < train[0]);
    assert_eq!(replay.choice().chosen, winner);
    assert_eq!(replay.key(), forks[winner].key());
    let test = [0, 1].map(|i| timings[i].summarize(48..).0);
    println!(
        "selected={} replay={:016x} validation_ns={test:?} validation_selected_ns={}",
        winner,
        replay.key(),
        test[winner]
    );
}

// Two additions share a product. Keeping both uncontracted copies of
// that product can be cheaper than recomputing one of them inside an FMA.
// Use the same learned row at both sites, with no per-site override in replay.
fn shared_product() -> SearchModel {
    use pixelflow_pipeline::decision_credit::two_step_credit;
    let (x, y) = (Kernel::x(), Kernel::y());
    let ab = x.mul(&y);
    let pair = |c, d| x.add(&Kernel::from(c)).mul(&y.add(&Kernel::from(d)));
    let k = ab.add(&pair(3., 2.)).mul(&ab.add(&pair(7., 5.)));
    let shape = LatticeShape::new([64, 64]);
    let mut base = pixelflow_codegen::platform_search_model().clone();
    base.exploration.binding = binding::Weights::ZERO;
    let prices = [
        binding::Weights::ZERO,
        binding::Weights {
            from_end: 1,
            ..binding::Weights::ZERO
        },
    ];
    let optimizer = |model: &SearchModel| {
        ProductionBaseline::optimizer(shape)
            .rules(RuleSet::new(vec![FmaFusion::new()]))
            .model(model)
            .budget(Budget::Applications(2))
    };
    let run = |path: [usize; 2]| {
        let opt = optimizer(&base).observe(Some(Box::new(KeepJournal)));
        let mut g = opt.egraph();
        g.record_binding_choices();
        let root = insert(k.term(), &mut g, Vocabulary::Runtime).expect("insert");
        let mut targets = g.find_rewrite_matches();
        targets.sort_by_key(|t| t.tag);
        assert_eq!(targets.len(), 2, "two matching additions");
        for (target, pick) in targets.iter().zip(path) {
            assert!(
                g.apply_with_binding_prices(target, prices[pick]),
                "stale FMA target"
            );
        }
        assert_eq!(g.application_count(), 2);
        let choices: [binding::Selection; 2] = g
            .journal()
            .applications()
            .map(|(_, r)| {
                assert!(r.changed(), "missing rewrite");
                *r.binding.clone().expect("missing binding")
            })
            .collect::<Vec<_>>()
            .try_into()
            .expect("two commits");
        assert_eq!(choices.each_ref().map(|s| s.chosen), path);
        let output = opt.extract_prefix(&g, root);
        println!(
            "path={path:?} tags={:?} term={:016x}",
            choices.each_ref().map(|s| s.tag),
            output.0.term(output.1).key().bits()
        );
        (output, choices)
    };
    let paths = [[0, 0], [0, 1], [1, 0], [1, 1]].map(run);
    let results = BenchSession::new()
        .interleave_lattice(paths.iter().map(|((a, r), _)| (a, *r)), shape, 307, 96)
        .expect("native shared product");
    let timings = &results.timings;
    for (i, t) in timings.iter().enumerate() {
        println!(
            "path_id={i} native_bytes={} identical_to={} changed_outputs={} samples_ns_per_output={:?}",
            t.bytes,
            t.identical_to,
            t.num.changed_outputs,
            t.samples.iter().map(|s| s.get()).collect::<Vec<_>>()
        );
    }
    // Coalesce byte-identical programs for the intervention. Timing noise
    // between replicas of the same image must not train the model.
    let train = [0, 1, 2, 3].map(|i| timings[timings[i].identical_to].summarize(..48).0);
    let gradient = two_step_credit(
        std::array::from_fn(|i| std::array::from_fn(|j| paths[2 * i + j].1.each_ref())),
        [[train[0], train[1]], [train[2], train[3]]].map(|t| t.map(ticks)),
    );
    println!("training_ns={train:?} gradient_x8_fs={gradient:?}");
    let update = binding::COLUMNS
        .iter()
        .copied()
        .zip(gradient)
        .map(|(k, g)| (("exploration.binding", k), u32::from(g < 0)));
    let learned = base.reweighted(update).expect("reweight binding");
    let (mut opt, mut g) = {
        let o = optimizer(&learned);
        let g = o.egraph();
        (o, g)
    };
    let root = insert(k.term(), &mut g, Vocabulary::Runtime).expect("reinsert");
    let picked = opt.run(&mut g, root);
    assert_eq!(g.application_count(), 2);
    let (arena, r) = picked.to_arena(&g, root);
    let replay = arena.term(r).key();
    let predict = |s: &binding::Selection| {
        s.alternatives
            .iter()
            .enumerate()
            .min_by_key(|(_, input)| learned.exploration.binding.dot(**input))
            .expect("support")
            .0
    };
    let first = predict(&paths[0].1[0]);
    let predicted = [first, predict(&paths[2 * first].1[1])];
    let idx = 2 * predicted[0] + predicted[1];
    let (a, r) = &paths[idx].0;
    assert_eq!(
        replay,
        a.term(*r).key(),
        "ordinary sweep must reach the measured path"
    );
    let validation = [0, 1, 2, 3].map(|i| timings[i].summarize(48..).0);
    println!(
        "two_step selected={predicted:?} replay={:016x} validation_ns={validation:?} validation_selected_ns={}",
        replay.bits(),
        validation[idx]
    );
    learned
}

// Apply the learned row unchanged to the complete runtime rule set. Use
// the production seed, including conditional alternatives and actual slots.
// The journal is for attribution. It makes these runs unsuitable for
// measuring compiler latency.
fn held_out(tuned: &SearchModel) {
    let shape = LatticeShape::new([64, 64]);
    let stock = pixelflow_codegen::platform_search_model();
    assert_eq!(stock.exploration.binding, binding::Weights::ZERO);
    let mut clock = BenchSession::new();
    println!(
        "transfer,fixture,applications,ambiguous,later,changed_later,term,bytes,same_image,changed_outputs,stock_ns,trial_ns"
    );
    for (i, (name, _, kernel)) in fixtures::evaluation().into_iter().enumerate() {
        let mut arena = ExprArena::new();
        let root = arena.splice_term(kernel.term());
        let term = arena.term(root);
        let pair = [stock, tuned].map(|model| {
            let mut opt = ProductionBaseline::optimizer(shape)
                .model(model)
                .observe(Some(Box::new(KeepJournal)));
            let (mut g, seed) =
                pixelflow_search::runtime::seed_with_witness(term, &opt).expect("production seed");
            g.record_binding_choices();
            let result = opt.run(&mut g, seed.root);
            let (output, id) = result.to_arena(&g, seed.root);
            let (output, id) = output.relink(id, arena.buffers(), arena.uniforms());
            let (output, id) =
                pixelflow_ir::passes::lower_dwrt_owned(&output, id).expect("lower derivatives");
            // The callback forces a complete binding scan. Prove this
            // changes neither the selected term nor the native inputs.
            let ordinary =
                pixelflow_search::runtime::optimize_runtime_with_search(term, shape, model)
                    .expect("ordinary runtime selection");
            let (a, r) = ordinary
                .0
                .relink(ordinary.1, arena.buffers(), arena.uniforms());
            let (a, r) =
                pixelflow_ir::passes::lower_dwrt_owned(&a, r).expect("ordinary derivatives");
            assert_eq!(
                output.term(id).key(),
                a.term(r).key(),
                "journal changed {name}"
            );
            assert_eq!(
                output.uniforms(),
                a.uniforms(),
                "caller slots changed {name}"
            );
            let mut ambiguous = 0;
            let mut later = 0;
            let mut changed_later = 0;
            for (_, record) in g.journal().applications() {
                if let Some(choice) = &record.binding {
                    ambiguous += usize::from(choice.alternatives.len() > 1);
                    if choice.chosen > 0 {
                        later += 1;
                        changed_later += usize::from(record.changed());
                    }
                }
            }
            assert_eq!(g.application_count(), g.journal().recorded_count() as u64);
            (
                output,
                id,
                g.application_count(),
                ambiguous,
                later,
                changed_later,
            )
        });
        let run = clock
            .interleave_lattice(pair.iter().map(|p| (&p.0, p.1)), shape, 971 + i as u64, 48)
            .expect("held-out measurement");
        let ns = [0, 1].map(|j| run.timings[j].summarize(..).0);
        for (j, (output, id, applications, ambiguous, later, changed)) in pair.iter().enumerate() {
            let t = &run.timings[j];
            println!(
                "{},{name},{applications},{ambiguous},{later},{changed},{:016x},{},{},{},{},{}",
                ["stock", "trial"][j],
                output.term(*id).key().bits(),
                t.bytes,
                run.timings[1].identical_to == 0,
                t.num.changed_outputs,
                ns[0],
                ns[1]
            );
        }
    }
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    assert!(
        args.is_empty() || args == ["--held-out"],
        "expected optional --held-out"
    );
    single_site();
    let learned = shared_product();
    if !args.is_empty() {
        held_out(&learned);
    }
}
