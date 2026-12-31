//! `PIXELFLOW_SATURATION_CEILING_MS` — the diagnostic override on
//! `Optimizer::production()`'s wall-clock safety ceiling
//! (`docs/archive/plans/2026-09-01-production-budget-determinism.md`).
//!
//! Each case runs in a fresh child process so mutating the env var never
//! races with sibling tests in the same binary.

use std::process::Command;

use crate::ir::OpKind;
use crate::ir::arena::{ExprArena, ExprId};
use crate::search::egraph::native::Optimizer;

const VAR: &str = "PIXELFLOW_SATURATION_CEILING_MS";
const CHILD: &str = "PF_TEST_CEILING_CHILD";

/// A classical-tier expression (200+ nodes) substantial enough that
/// saturating it measurably exceeds 1ms even release-optimized, and by a
/// wide margin in the unoptimized `dev` profile `cargo test` runs under —
/// the same opt-level-0 regime the calibration doc's whole argument is
/// about.
fn fixture() -> (ExprArena, ExprId) {
    let mut a = ExprArena::new();
    let mut cur = a.push_var(0);
    for i in 0..40u32 {
        let v = a.push_var((i % 4) as u8);
        let c = a.push_const(1.0 + i as f32 * 0.01);
        let sum = a.push_binary(OpKind::Add, cur, v);
        let prod = a.push_binary(OpKind::Mul, sum, c);
        cur = a.push_binary(OpKind::Sub, prod, v);
    }
    (a, cur)
}

fn arena_shape_hex(arena: &ExprArena, root: ExprId) -> String {
    arena
        .term(root)
        .canonical()
        .key
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn optimize(arena: &ExprArena, root: ExprId) -> (ExprArena, ExprId) {
    let mut optimizer = Optimizer::production();
    let mut eg = optimizer.egraph();
    let root_class = crate::search::egraph::native::insert(
        arena.term(root),
        &mut eg,
        crate::search::egraph::Vocabulary::Templates,
    )
    .expect("insert into e-graph");
    let optimized = optimizer.run(&mut eg, root_class);
    optimized.to_arena(&eg, root_class)
}

fn run_child(test_name: &str, value: Option<&str>) -> std::process::Output {
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact", test_name, "--nocapture"])
        .env(CHILD, "1")
        .env_remove(VAR);
    if let Some(v) = value {
        cmd.env(VAR, v);
    }
    cmd.output().expect("spawn saturation ceiling child")
}

fn extract_shape(output: &std::process::Output) -> String {
    assert!(
        output.status.success(),
        "child failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    stdout
        .lines()
        .find_map(|line| line.strip_prefix("SHAPE "))
        .expect("child printed SHAPE")
        .to_string()
}

/// The invariant the calibration doc states outright: the override can only
/// change *whether `Optimizer::run` panics*, never what it computes. A tiny
/// override must panic; a generous one, `off`, and unset must all succeed
/// and must all extract byte-identical terms.
#[test]
fn the_override_changes_only_whether_run_panics_never_what_it_computes() {
    const NAME: &str = "tests::saturation_ceiling_env::the_override_changes_only_whether_run_panics_never_what_it_computes";
    if std::env::var_os(CHILD).is_some() {
        let (arena, root) = fixture();
        let (opt_arena, opt_root) = optimize(&arena, root);
        println!("SHAPE {}", arena_shape_hex(&opt_arena, opt_root));
        return;
    }

    let baseline = extract_shape(&run_child(NAME, None));

    let tiny = run_child(NAME, Some("1"));
    assert!(
        !tiny.status.success(),
        "a 1ms PIXELFLOW_SATURATION_CEILING_MS must panic on a classical-tier run"
    );

    let generous = extract_shape(&run_child(NAME, Some("600000")));
    let disabled = extract_shape(&run_child(NAME, Some("off")));

    assert_eq!(
        baseline, generous,
        "a generous ceiling override must not change the extracted term"
    );
    assert_eq!(
        baseline, disabled,
        "disabling the ceiling must not change the extracted term"
    );
}

/// An unparsable value fails loudly rather than silently picking a default —
/// the no-silent-failures half of the override's contract.
#[test]
fn an_unparsable_override_panics_rather_than_picking_a_default() {
    const NAME: &str = "tests::saturation_ceiling_env::an_unparsable_override_panics_rather_than_picking_a_default";
    if std::env::var_os(CHILD).is_some() {
        let (arena, root) = fixture();
        let _ = optimize(&arena, root);
        return;
    }

    let output = run_child(NAME, Some("banana"));
    assert!(
        !output.status.success(),
        "an unparsable PIXELFLOW_SATURATION_CEILING_MS must panic, not silently pick a default"
    );
}
