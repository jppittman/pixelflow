//! Production's application-budget calibration
//! (`docs/archive/plans/2026-09-01-production-budget-determinism.md`), pinned as
//! tests rather than left as prose two commits could quietly drift apart
//! from.

use pixelflow_ir::OpKind;
use pixelflow_ir::arena::{ExprArena, ExprId};
use pixelflow_search::egraph::native::{
    APPLICATIONS_PER_CLASS, Budget, CLASSICAL_CLASS_CEILING, CLASSICAL_CLASS_FLOOR,
    CLASSICAL_CLASSES_PER_INSERTED_CLASS, HARD_MINTED_LIMIT, InputSize, Optimizer,
    SaturationConfig, config_for_node_count,
};

/// A mid-sized expression with sharing and several rule families in reach —
/// the same shape `optimizer_laws.rs`'s fixture uses, duplicated here rather
/// than shared across `tests/` binaries (each integration test file is its
/// own crate).
fn fixture() -> (ExprArena, ExprId) {
    let mut a = ExprArena::new();
    let x = a.push_var(0);
    let y = a.push_var(1);
    let z = a.push_var(2);
    let one = a.push_const(1.0);
    let two = a.push_const(2.0);

    let xx = a.push_binary(OpKind::Mul, x, x);
    let yy = a.push_binary(OpKind::Mul, y, y);
    let sum = a.push_binary(OpKind::Add, xx, yy);
    let scaled = a.push_binary(OpKind::Mul, sum, two);
    let offset = a.push_binary(OpKind::Add, sum, one);
    let prod = a.push_binary(OpKind::Mul, scaled, offset);
    let with_z = a.push_binary(OpKind::Add, prod, z);
    let neg = a.push_unary(OpKind::Neg, with_z);
    let root = a.push_binary(OpKind::Sub, with_z, neg);
    (a, root)
}

/// A structural rendering of the extracted DAG, for equality comparisons —
/// the arena is append-only and extraction emits children before parents,
/// so this is already canonical for a given configuration.
fn arena_shape(arena: &ExprArena, root: ExprId) -> Vec<u8> {
    arena.term(root).canonical().key
}

// ---------------------------------------------------------------------------
// Calibration: the application budget must not newly truncate anything
// observed in either 2026-09-01 corpus.
// ---------------------------------------------------------------------------

/// One row of the calibration table in
/// `docs/archive/plans/2026-09-01-production-budget-determinism.md`'s "Applications
/// at a deterministic stop, per tier" section: the highest application count
/// either corpus observed at a deterministic stop (class cap or quiescence,
/// never a clock) for that tier.
struct CalibrationRow {
    tier: &'static str,
    corpus: &'static str,
    /// Applications at the deterministic stop — `p100` (the observed
    /// maximum) where the source table has one, else the largest
    /// non-timeout figure recorded for that row.
    p100_applications: u64,
}

/// Every row the calibration doc measured 2026-09-01. Transcribed from the
/// doc's own table, not re-derived — this file is the fixture the doc's
/// "Decision: the application budgets" section promises, not a second
/// measurement.
const CALIBRATION: &[CalibrationRow] = &[
    CalibrationRow {
        tier: "blitz",
        corpus: "#1084 DEV, quiesced only",
        p100_applications: 45,
    },
    CalibrationRow {
        tier: "blitz",
        corpus: "#1087 real (space glyph)",
        p100_applications: 0,
    },
    CalibrationRow {
        tier: "rapid",
        corpus: "#1084 DEV",
        p100_applications: 1_862,
    },
    CalibrationRow {
        tier: "classical",
        corpus: "#1087 real, ref (no clock, MintedCap)",
        p100_applications: 55_242,
    },
    CalibrationRow {
        tier: "classical",
        corpus: "#1084 DEV, quiesced only",
        p100_applications: 38_645,
    },
];

fn max_applications_for_tier(tier: &str) -> u64 {
    match tier {
        "blitz" => SaturationConfig::blitz().max_applications,
        "rapid" => SaturationConfig::rapid().max_applications,
        "classical" => SaturationConfig::classical().max_applications,
        other => panic!("no such tier: {other}"),
    }
}

/// The application budget must sit strictly above every deterministic-stop
/// application count either corpus measured, at that row's own tier — the
/// property the calibration doc's "gate this satisfies" section states in
/// prose. A future change to the constants that drops below any of these
/// would newly truncate a kernel that used to reach its class cap or
/// quiesce cleanly, silently making that kernel's extraction worse.
#[test]
fn the_application_budget_exceeds_every_calibrated_deterministic_stop() {
    for row in CALIBRATION {
        let budget = max_applications_for_tier(row.tier);
        assert!(
            budget > row.p100_applications,
            "{} tier's max_applications ({budget}) does not exceed the {} corpus's \
             observed deterministic-stop application count ({}) — this would newly \
             truncate a kernel that used to reach its class cap or quiesce cleanly",
            row.tier,
            row.corpus,
            row.p100_applications,
        );
    }
}

/// The class and iteration caps: blitz and rapid as the calibration doc
/// left them, classical at the doc's 5,000 as its **floor** — the cap every
/// classical kernel had before the 2026-09-08 class-cap sweep, and the one
/// every kernel of at most 625 inserted classes still has.
#[test]
fn class_and_iteration_caps_are_pinned() {
    let blitz = SaturationConfig::blitz();
    let rapid = SaturationConfig::rapid();
    let classical = SaturationConfig::classical();

    assert_eq!((blitz.max_iterations, blitz.max_minted), (20, 500));
    assert_eq!((rapid.max_iterations, rapid.max_minted), (50, 2_000));
    assert_eq!(
        (classical.max_iterations, classical.max_minted),
        (100, CLASSICAL_CLASS_FLOOR)
    );
    assert_eq!(CLASSICAL_CLASS_FLOOR, 5_000);
}

/// The classical cap is sized by the input the e-graph holds
/// (`docs/results/2026-09-08-class-cap-sweep.md`): a fixed number of
/// classes per inserted class, clamped between the floor and the ceiling,
/// with the application budget and the safety ceiling scaling with it at
/// the calibration doc's own ratios (40 applications per class; 1.5 ms per
/// application, which is the doc's 30 s / 120 s / 300 s at the three
/// presets and 3,000 s at the ceiling).
#[test]
fn the_classical_cap_grows_with_the_inserted_input() {
    let per_class = CLASSICAL_CLASSES_PER_INSERTED_CLASS;
    // Up to the floor's worth of input, the floor: 625 inserted classes.
    let floor_input = CLASSICAL_CLASS_FLOOR / per_class;
    assert_eq!(floor_input, 625);
    let small = SaturationConfig::classical_for(floor_input);
    assert_eq!(small, SaturationConfig::classical());
    assert_eq!(
        SaturationConfig::classical_for(floor_input + 1).max_minted,
        CLASSICAL_CLASS_FLOOR + per_class
    );
    // Between the floor and the ceiling, 8 per inserted class:
    // glyph16:U+0038 (3,405 inserted classes, the sweep's worked example)
    // gets 27,240.
    let inserted = 3_405;
    let mid = SaturationConfig::classical_for(inserted);
    assert_eq!(mid.max_minted, 27_240);
    assert_eq!(mid.max_iterations, 100);
    assert_eq!(
        mid.max_applications,
        mid.max_minted as u64 * APPLICATIONS_PER_CLASS
    );
    assert_eq!(
        mid.safety_ceiling,
        std::time::Duration::from_micros(1_500) * u32::try_from(mid.max_applications).unwrap()
    );
    // Past the ceiling's worth of input (6,250 inserted classes), the
    // ceiling — which is under the hard limit the saturation loop clamps
    // every cap to.
    let big = SaturationConfig::classical_for(usize::MAX);
    assert_eq!(big.max_minted, CLASSICAL_CLASS_CEILING);
    assert_eq!(CLASSICAL_CLASS_CEILING, 50_000);
    assert_eq!(
        SaturationConfig::classical_for(CLASSICAL_CLASS_CEILING / per_class),
        big
    );
    assert_eq!(big.max_applications, 2_000_000);
    assert_eq!(big.safety_ceiling, std::time::Duration::from_secs(3_000));
    // `CLASSICAL_CLASS_CEILING <= HARD_MINTED_LIMIT` is asserted at compile
    // time beside the constants; what a run can check is that the clamp
    // honours the hard limit at the top.
    assert!(big.max_minted <= HARD_MINTED_LIMIT);
    // The three named presets are the same derivation at their caps.
    for preset in [
        SaturationConfig::blitz(),
        SaturationConfig::rapid(),
        SaturationConfig::classical(),
    ] {
        assert_eq!(
            preset.max_applications,
            preset.max_minted as u64 * APPLICATIONS_PER_CLASS
        );
    }
    assert_eq!(
        SaturationConfig::classical().safety_ceiling,
        std::time::Duration::from_secs(300)
    );
    assert_eq!(
        SaturationConfig::blitz().safety_ceiling,
        std::time::Duration::from_secs(30)
    );
}

/// Production keys the tier and the classical cap on one number, the
/// inserted class count: the hash-consed size of the term, which is a
/// function of the term and not of how an arena happened to spell it.
#[test]
fn production_limits_key_on_the_inserted_class_count() {
    let big_input = InputSize { classes: 3_405 };
    let limits = Budget::Production.limits(big_input);
    assert_eq!(limits.minted, 3_405 * CLASSICAL_CLASSES_PER_INSERTED_CLASS);
    assert_eq!(
        limits.applications,
        Some(limits.minted as u64 * APPLICATIONS_PER_CLASS)
    );
    // The chrome scene: a 390,815-node tree that inserts to 465 classes
    // keeps the floor.
    let chrome = InputSize { classes: 465 };
    assert_eq!(
        Budget::Production.limits(chrome).minted,
        CLASSICAL_CLASS_FLOOR
    );
    // A rapid-tier kernel is not touched by the classical rule.
    let rapid = InputSize { classes: 40 };
    assert_eq!(Budget::Production.limits(rapid).minted, 2_000);
    // The tier follows the class count: a term that inserts to 10,000
    // classes is classical, and sized past the floor to the ceiling.
    let huge = InputSize { classes: 10_000 };
    assert_eq!(
        Budget::Production.limits(huge).minted,
        CLASSICAL_CLASS_CEILING
    );
    // The count-only lookup is the floor.
    assert_eq!(
        config_for_node_count(8_000).max_minted,
        CLASSICAL_CLASS_FLOOR
    );
}

/// The optimizer reads the tier off the graph it is handed: the class count
/// the input inserted to, which is a function of the term and so of the
/// saturation cache's key — not of a size its caller measured on whichever
/// arena it happened to build.
#[test]
fn the_tier_is_read_off_the_graph() {
    use pixelflow_search::egraph::native::ENode;

    // A left-leaning sum of `terms` distinct variables: `2 * terms - 1`
    // classes. Returns the classes inserted and the minted-id cap the
    // production optimizer then holds the run to.
    fn run_sum_of(terms: u8) -> (usize, usize) {
        let mut optimizer = Optimizer::production().no_ceiling();
        let mut eg = optimizer.egraph();
        let mut acc = eg.add(ENode::Var(0));
        for var in 1..terms {
            let next = eg.add(ENode::Var(var));
            acc = eg.add(ENode::apply(OpKind::Add, &[acc, next]));
        }
        let classes = eg.num_classes();
        let optimized = optimizer.run(&mut eg, acc);
        (classes, optimized.stats.limits.minted)
    }

    assert_eq!(run_sum_of(4), (7, 500), "blitz");
    assert_eq!(run_sum_of(12), (23, 2_000), "rapid");
    assert_eq!(run_sum_of(40), (79, CLASSICAL_CLASS_FLOOR), "classical");
}

// ---------------------------------------------------------------------------
// Determinism under CPU contention
// ---------------------------------------------------------------------------

/// Saturating the same arena under the same (deterministic, application-
/// counted) budget produces byte-identical extractions and identical stop
/// reasons even while the machine is under artificial load — the property
/// the whole change exists to buy back from what wall-clock timeouts made
/// host-speed-dependent. Contention is simulated with in-process spinner
/// threads only, never external processes.
#[test]
fn saturation_is_deterministic_under_cpu_contention() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread;

    let (arena, root) = fixture();

    let stop = Arc::new(AtomicBool::new(false));
    let spinners: Vec<_> = (0..8)
        .map(|_| {
            let stop = stop.clone();
            thread::spawn(move || {
                // A tight, side-effect-free loop that keeps a core busy
                // without allocating or touching shared state — pure CPU
                // contention, nothing that could itself race with the
                // saturation runs below.
                let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
                while !stop.load(Ordering::Relaxed) {
                    x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    std::hint::black_box(x);
                }
            })
        })
        .collect();

    let mut runs = Vec::new();
    for _ in 0..6 {
        let mut optimizer = Optimizer::production();
        let mut eg = optimizer.egraph();
        let root_class = pixelflow_search::egraph::native::insert(
            arena.term(root),
            &mut eg,
            pixelflow_search::egraph::Vocabulary::Templates,
        )
        .expect("insert into e-graph");
        let optimized = optimizer.run(&mut eg, root_class);
        let stop_reason = optimized.stats.stop;
        let (out, out_root) = optimized.to_arena(&eg, root_class);
        runs.push((stop_reason, arena_shape(&out, out_root)));
    }

    stop.store(true, Ordering::Relaxed);
    for spinner in spinners {
        spinner.join().expect("spinner thread panicked");
    }

    let (reference_stop, reference_shape) = &runs[0];
    for (i, (stop_reason, shape)) in runs.iter().enumerate().skip(1) {
        assert_eq!(
            stop_reason, reference_stop,
            "run {i} stopped for a different reason under CPU contention than run 0"
        );
        assert_eq!(
            shape, reference_shape,
            "run {i} extracted a different term under CPU contention than run 0"
        );
    }
}

/// A budget keyed on the input's size reads it off the graph, so it refuses a
/// graph already rewritten: its class count is then the grown graph's, and the
/// tier would drift upward on every call.
#[test]
#[should_panic(expected = "already been rewritten")]
fn a_size_keyed_budget_refuses_a_graph_already_rewritten() {
    use pixelflow_search::egraph::native::ENode;

    let mut optimizer = Optimizer::production().no_ceiling();
    let mut eg = optimizer.egraph();
    let x = eg.add(ENode::Var(0));
    let zero = eg.add(ENode::constant(0.0));
    let root = eg.add(ENode::apply(OpKind::Add, &[x, zero]));
    let _first = optimizer.run(&mut eg, root);
    assert!(eg.application_count() > 0, "x + 0 must have been rewritten");
    let _second = optimizer.run(&mut eg, root);
}
