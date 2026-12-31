// src/math/pict_rewrite_tests.rs

//! Proof-of-concept #3: PICT-style pairwise (combinatorial) testing for the
//! e-graph rewrite rules.
//!
//! The existing `algebraic_rules_preserve_semantics` test hand-picks a handful
//! of expression templates and checks that optimization preserves semantics.
//! That is exactly the situation PICT is built for: the space of expression
//! *shapes* — (outer op) × (unary wrapper) × (left subtree) × (right subtree) ×
//! (constant) — is far too large to enumerate (4 × 5 × 7 × 7 × 5 = 4900 here),
//! yet most rewrite bugs are triggered by the interaction of at most two of
//! those choices. A pairwise covering array exercises every 2-way interaction
//! in a few dozen cases.
//!
//! ## Oracle: algebraic equivalence, not bit-exact FP
//!
//! The rewrite rules are explicitly allowed to reassociate, distribute, and
//! fuse (`a*b + c → fma(a,b,c)`), all of which change floating-point rounding.
//! So the oracle compares the optimized expression against the original with a
//! generous *relative* tolerance and ignores any sample point where either
//! side is non-finite (a singularity such as `recip(0)`, where "algebra
//! allows" the two forms to differ). Only a genuine change in the mathematical
//! value — a divergence between two finite results — is a failure.
//!
//! The generator is the same dependency-free pairwise routine used by the
//! other two POCs, duplicated per the workspace's minimal-dependency policy.

use crate::ir::arena::{ExprArena, ExprId};
use crate::ir::{ExprData, Lit, OpKind};
use crate::search::egraph::{EGraph, ENode, RuleSet, Saturation, SaturationConfig, extract_dag};
use crate::search::math::all_rules;

// ============================================================================
// Pairwise covering-array generator (see the ANSI/SGR POC for the annotated
// version; this is a verbatim copy).
// ============================================================================

fn pairwise(level_counts: &[usize]) -> Vec<Vec<usize>> {
    use std::collections::BTreeSet;

    let n = level_counts.len();
    assert!(n >= 2);
    assert!(level_counts.iter().all(|&c| c >= 1));

    let mut uncovered: BTreeSet<(usize, usize, usize, usize)> = BTreeSet::new();
    for i in 0..n {
        for j in (i + 1)..n {
            for a in 0..level_counts[i] {
                for b in 0..level_counts[j] {
                    uncovered.insert((i, a, j, b));
                }
            }
        }
    }

    let pair_key = |i: usize, a: usize, j: usize, b: usize| {
        if i < j { (i, a, j, b) } else { (j, b, i, a) }
    };

    let mut rows: Vec<Vec<usize>> = Vec::new();
    while let Some(&(si, sa, sj, sb)) = uncovered.iter().next() {
        let mut row: Vec<Option<usize>> = vec![None; n];
        row[si] = Some(sa);
        row[sj] = Some(sb);

        for f in 0..n {
            if row[f].is_some() {
                continue;
            }
            let mut best_level = 0;
            let mut best_gain = usize::MAX;
            for level in 0..level_counts[f] {
                let mut gain = 0;
                for (g, assigned) in row.iter().enumerate() {
                    let Some(av) = *assigned else { continue };
                    let (i, a, j, b) = pair_key(f, level, g, av);
                    if uncovered.contains(&(i, a, j, b)) {
                        gain += 1;
                    }
                }
                if best_gain == usize::MAX || gain > best_gain {
                    best_gain = gain;
                    best_level = level;
                }
            }
            row[f] = Some(best_level);
        }

        let row: Vec<usize> = row.into_iter().map(|v| v.unwrap()).collect();
        for i in 0..n {
            for j in (i + 1)..n {
                uncovered.remove(&(i, row[i], j, row[j]));
            }
        }
        rows.push(row);
    }
    rows
}

// ============================================================================
// E-graph plumbing (mirrors the harness in `math::tests`).
// ============================================================================

/// `kind`, once it is known to be an op a rewrite template may name: the
/// harness covers what the rule set can rewrite, and a kind outside it is a
/// generator bug to hear about.
fn named_op(kind: OpKind) -> OpKind {
    assert!(
        crate::search::egraph::ops::template_may_name(kind),
        "{kind:?} is not an op a rewrite template may name"
    );
    kind
}

fn expr_to_egraph(
    arena: &ExprArena,
    id: ExprId,
    egraph: &mut EGraph,
) -> crate::search::egraph::EClassId {
    let n = arena.at(id);
    let id_of = |c| arena.id_of(c);
    match (n.get(), &*n.kids()) {
        (ExprData::Placeholder(identity), _) => {
            panic!("fold index scope {identity} reached the pict rewrite tests")
        }
        (ExprData::Var(idx), _) => egraph.add(ENode::Var(*idx)),
        (ExprData::Const(val), _) => egraph.add(ENode::Const(*val)),
        (ExprData::Ref(k) | ExprData::Apply(k), _) => {
            panic!("{k:?} reached the pict rewrite tests")
        }
        (ExprData::Precision(_), _) => panic!("unresolved precision in exact pict template"),
        (ExprData::Reduce(_), _) => panic!("a bounded fold reached the pict rewrite tests"),
        (ExprData::Op(kind), &[a]) => {
            let ca = expr_to_egraph(arena, id_of(a), egraph);
            egraph.add(ENode::apply(named_op(*kind), &[ca]))
        }
        (ExprData::Op(kind), &[a, b]) => {
            let ca = expr_to_egraph(arena, id_of(a), egraph);
            let cb = expr_to_egraph(arena, id_of(b), egraph);
            egraph.add(ENode::apply(named_op(*kind), &[ca, cb]))
        }
        (ExprData::Op(kind), &[a, b, c]) => {
            let ca = expr_to_egraph(arena, id_of(a), egraph);
            let cb = expr_to_egraph(arena, id_of(b), egraph);
            let cc = expr_to_egraph(arena, id_of(c), egraph);
            egraph.add(ENode::apply(named_op(*kind), &[ca, cb, cc]))
        }
        (ExprData::Param(_) | ExprData::Buffer(_) | ExprData::Uniform(_) | ExprData::Op(_), _) => {
            panic!("unsupported node in rewrite POC")
        }
    }
}

/// Evaluate an arena expression with **exact** transcendentals.
///
/// This sweep asks an *algebraic* question — "does this rewrite rule preserve
/// mathematical value?" — so its oracle must be exact math, not the language's
/// approximation. Evaluating with `crate::ir::eval_scalar` (the language's
/// semantics) instead reports sound rules as unsound: `cos` is expanded as
/// `sin(x + π/2)`, which is not an even function, so the algebraically valid
/// parity rewrite `cos(-x) → cos(x)` shifts the result by up to 7e-2. That is
/// a defect in the expansion, tracked separately; masking it by loosening
/// `REL_EPS` to 1e-1 would blind this sweep to genuine unsoundness, which
/// changes values by O(1).
///
/// Primitives delegate to the IR's own evaluation; only the transcendentals
/// are overridden with the host's exact versions. `pixelflow-search` is a
/// host-only crate (e-graph + NNUE training), so std math here is fine — it is
/// a test oracle, never a runtime path.
fn eval_arena(arena: &ExprArena, id: ExprId, vars: &[f32; 4]) -> f32 {
    let rec = |c: crate::ir::Node<'_, ExprData>| eval_arena(arena, arena.id_of(c), vars);
    let n = arena.at(id);
    match (n.get(), &*n.kids()) {
        (ExprData::Var(i), _) => vars[*i as usize],
        (ExprData::Const(Lit::Real(c)), _) => *c,
        (ExprData::Op(op), &[a]) => exact_unary(*op, rec(a)),
        (ExprData::Op(op), &[a, b]) => exact_binary(*op, rec(a), rec(b)),
        (ExprData::Op(op), &[a, b, c]) => op
            .eval_ternary(Lit::Real(rec(a)), Lit::Real(rec(b)), Lit::Real(rec(c)))
            .and_then(Lit::real)
            .unwrap_or_else(|| panic!("exact oracle: ternary {op:?}")),
        (other, _) => panic!("exact oracle: unsupported node {other:?}"),
    }
}

/// Exact unary: transcendentals from the host, everything else from the IR.
fn exact_unary(op: OpKind, x: f32) -> f32 {
    match op {
        OpKind::Sin => x.sin(),
        OpKind::Cos => x.cos(),
        OpKind::Tan => x.tan(),
        OpKind::Asin => x.asin(),
        OpKind::Acos => x.acos(),
        OpKind::Atan => x.atan(),
        OpKind::Exp => x.exp(),
        OpKind::Exp2 => x.exp2(),
        OpKind::Ln => x.ln(),
        OpKind::Log2 => x.log2(),
        OpKind::Log10 => x.log10(),
        _ => op
            .eval_unary(Lit::Real(x))
            .and_then(Lit::real)
            .unwrap_or_else(|| panic!("exact oracle: unary {op:?}")),
    }
}

/// Exact binary: see [`exact_unary`].
fn exact_binary(op: OpKind, x: f32, y: f32) -> f32 {
    match op {
        OpKind::Atan2 => x.atan2(y),
        OpKind::Pow => x.powf(y),
        _ => op
            .eval_binary(Lit::Real(x), Lit::Real(y))
            .and_then(Lit::real)
            .unwrap_or_else(|| panic!("exact oracle: binary {op:?}")),
    }
}

// ============================================================================
// The combinatorial model of expression shapes.
// ============================================================================

const OUTER_OPS: [OpKind; 4] = [OpKind::Add, OpKind::Sub, OpKind::Mul, OpKind::Div];

/// Unary wrapper applied to the whole expression. `None` means "no wrapper".
/// Includes transcendentals to engage the parity/trig/exp rewrite rules.
const UNARY_WRAPPERS: [Option<OpKind>; 8] = [
    None,
    Some(OpKind::Neg),
    Some(OpKind::Abs),
    Some(OpKind::Sqrt),
    Some(OpKind::Recip),
    Some(OpKind::Sin),
    Some(OpKind::Cos),
    Some(OpKind::Exp),
];

const CONSTS: [f32; 5] = [0.0, 1.0, 2.0, -1.0, 0.5];

const SHAPE_COUNT: usize = 10;

/// Build one operand subtree. `konst` is used by the constant-bearing shapes.
fn build_shape(a: &mut ExprArena, shape: usize, konst: f32) -> ExprId {
    match shape {
        0 => a.push_var(0),
        1 => a.push_var(1),
        2 => {
            let (l, r) = (a.push_var(0), a.push_var(1));
            a.push_binary(OpKind::Add, l, r)
        }
        3 => {
            let (l, r) = (a.push_var(0), a.push_var(2));
            a.push_binary(OpKind::Mul, l, r)
        }
        4 => {
            let v = a.push_var(0);
            a.push_unary(OpKind::Neg, v)
        }
        5 => {
            let (l, r) = (a.push_var(0), a.push_const(konst));
            a.push_binary(OpKind::Sub, l, r)
        }
        6 => {
            let (l, r) = (a.push_var(1), a.push_const(konst));
            a.push_binary(OpKind::Mul, l, r)
        }
        // Shapes that hand the parity/trig rules their exact rewrite patterns.
        7 => {
            let v = a.push_var(0);
            a.push_unary(OpKind::Sin, v)
        }
        8 => {
            // sin(neg(x)) — parity rule should rewrite to neg(sin(x)).
            let v = a.push_var(0);
            let n = a.push_unary(OpKind::Neg, v);
            a.push_unary(OpKind::Sin, n)
        }
        9 => {
            // cos(neg(x)) — parity rule should rewrite to cos(x).
            let v = a.push_var(1);
            let n = a.push_unary(OpKind::Neg, v);
            a.push_unary(OpKind::Cos, n)
        }
        _ => unreachable!(),
    }
}

/// One row of the covering array, resolved to the ops and shapes it names.
struct Recipe {
    outer: OpKind,
    wrapper: Option<OpKind>,
    left: usize,
    right: usize,
    konst: f32,
}

fn build_expr(a: &mut ExprArena, recipe: &Recipe) -> ExprId {
    let Recipe {
        outer,
        wrapper,
        left,
        right,
        konst,
    } = *recipe;
    let l = build_shape(a, left, konst);
    let r = build_shape(a, right, konst);
    let inner = a.push_binary(outer, l, r);
    match wrapper {
        None => inner,
        Some(op) => a.push_unary(op, inner),
    }
}

/// A deterministic spread of sample points (no RNG — reproducible failures).
fn test_points() -> Vec<[f32; 4]> {
    let base = [-2.0f32, -0.75, -0.1, 0.1, 0.5, 1.0, 1.5, 3.0];
    let mut pts = Vec::new();
    for (i, &x) in base.iter().enumerate() {
        let y = base[(i + 1) % base.len()];
        let z = base[(i + 3) % base.len()];
        let w = base[(i + 5) % base.len()];
        pts.push([x, y, z, w]);
    }
    // A few explicit edge points.
    pts.push([0.0, 1.0, 2.0, 3.0]);
    pts.push([1.0, 1.0, 1.0, 1.0]);
    pts.push([-1.0, -1.0, -1.0, -1.0]);
    pts
}

/// Relative tolerance: rewrites may reassociate/fuse, so only a genuine change
/// in mathematical value (well beyond FP rounding) counts as a failure.
///
/// Tight, because this sweep is evaluated with the EXACT oracle below rather
/// than the language's approximating expansion — see `eval_arena_exact`.
const REL_EPS: f32 = 1e-3;

/// Adversarial cost models. Extracting the same saturated e-graph under each
/// pulls out a *different* rewritten form (the fma-favoring model extracts the
/// fused version, the neg/recip-favoring model extracts the canonicalized
/// `a + neg(b)` / `a * recip(b)` forms, and so on), so a single saturation
/// exercises many more rewrite rules than one extraction would.
fn adversarial_cost_models() -> Vec<(&'static str, crate::search::egraph::CostModel)> {
    use crate::search::egraph::CostModel;
    let cheap = 1;
    let dear = 1000;

    let mut fma = CostModel::new();
    fma.set_cost(OpKind::MulAdd, cheap);

    let mut canonical = CostModel::new();
    canonical.set_cost(OpKind::Neg, cheap);
    canonical.set_cost(OpKind::Recip, cheap);
    canonical.set_cost(OpKind::Sub, dear);
    canonical.set_cost(OpKind::Div, dear);

    let mut cheap_add = CostModel::new();
    cheap_add.set_cost(OpKind::Add, cheap);
    cheap_add.set_cost(OpKind::Mul, dear);

    let mut cheap_mul = CostModel::new();
    cheap_mul.set_cost(OpKind::Mul, cheap);
    cheap_mul.set_cost(OpKind::Add, dear);

    vec![
        ("default", CostModel::new()),
        ("fma", fma),
        ("canonical", canonical),
        ("cheap_add", cheap_add),
        ("cheap_mul", cheap_mul),
    ]
}

#[test]
fn pict_rewrite_rules_preserve_semantics() {
    let level_counts = [
        OUTER_OPS.len(),
        UNARY_WRAPPERS.len(),
        SHAPE_COUNT,
        SHAPE_COUNT,
        CONSTS.len(),
    ];
    let rows = pairwise(&level_counts);
    let exhaustive: usize = level_counts.iter().product();
    let points = test_points();

    assert!(!all_rules().is_empty(), "expected a non-empty rule set");

    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let chunk_size = rows.len().div_ceil(num_threads);

    let mut handles = Vec::new();
    for chunk in rows.chunks(chunk_size) {
        let chunk = chunk.to_vec();
        let points = points.clone();

        handles.push(std::thread::spawn(move || {
            let mut failures = Vec::new();
            let mut changed = 0usize;

            for row in chunk {
                let outer = OUTER_OPS[row[0]];
                let wrapper = UNARY_WRAPPERS[row[1]];
                let (left, right) = (row[2], row[3]);
                let konst = CONSTS[row[4]];

        let mut arena = ExprArena::new();
        let recipe = Recipe {
            outer,
            wrapper,
            left,
            right,
            konst,
        };
        let root = build_expr(&mut arena, &recipe);
        let orig_str = arena.display(root).to_string();

        // Optimize the way the compiler does: build e-graph, saturate once,
        // then extract under several cost models — each pulls out a different
        // rewritten form from the same saturated graph.
        let mut eg = Saturation::over(RuleSet::new(all_rules()));
        let root_class = expr_to_egraph(&arena, root, &mut eg);
        let _ = SaturationConfig::compatibility(25).run(&mut eg);
        let canon_root = eg.find(root_class);

        for (model_name, costs) in adversarial_cost_models() {
            let dag = extract_dag(&eg, canon_root, &costs);
            let (opt_arena, opt_root) =
                dag.to_arena(eg.as_frozen());
            let opt_str = opt_arena.display(opt_root).to_string();
            if opt_str != orig_str {
                changed += 1;
            }

            for point in &points {
                let original = eval_arena(&arena, root, point);
                let optimized = eval_arena(&opt_arena, opt_root, point);

                // Singularities and overflow: "algebra allows" the two forms to
                // differ here, so this point does not constrain correctness.
                if !original.is_finite() || !optimized.is_finite() {
                    continue;
                }

                let diff = (original - optimized).abs();
                let denom = original.abs().max(1.0);
                if diff / denom > REL_EPS {
                    failures.push(format!(
                        "  [{model_name}] {orig_str}\n    rewrote to {opt_str}\n    at {point:?}: {original} vs {optimized} (rel diff {:.3e})",
                        diff / denom,
                    ));
                    break;
                }
            }
        }
    }
            (failures, changed)
        }));
    }

    let mut failures = Vec::new();
    let mut changed = 0;
    for handle in handles {
        let (mut t_failures, t_changed) = handle.join().unwrap();
        failures.append(&mut t_failures);
        changed += t_changed;
    }

    eprintln!(
        "PICT rewrite sweep: {} pairwise cases (vs {exhaustive} exhaustive), \
         extracted under {} cost models; {} extractions differed from input",
        rows.len(),
        adversarial_cost_models().len(),
        changed,
    );
    assert!(
        failures.is_empty(),
        "PICT pairwise rewrite testing found {} algebraically-unsound rewrite(s):\n{}",
        failures.len(),
        failures.join("\n"),
    );
}
