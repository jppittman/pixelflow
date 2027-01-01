//! The register allocator's prices are rows of the search model: a trial model
//! reaches it, its scores replay from the exported table, and a reprice moves
//! registers without moving a value.

use crate::codegen::emit::{CompileResult, Trips};
use crate::codegen::pipeline::compile_term_with_schedule;
use crate::codegen::platform_search_model;
use crate::ir::{Kernel, LatticeShape, Monoid, Uniform};
use crate::search::egraph::decision::SearchModel;
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

const WIDTH: usize = 64;
const HEIGHT: usize = 3;
/// More values live across the column loop than any tier has registers.
const INVARIANTS: usize = 40;

/// A column loop that reads `INVARIANTS` values computed once per row.
fn pressure() -> Kernel {
    (0..INVARIANTS).fold(Kernel::x(), |sum, i| {
        let per_row = Kernel::y().add(&Kernel::constant(i as f32 + 1.5)).sqrt();
        sum.mul(&per_row).add(&Kernel::x()).sqrt()
    })
}

fn compile(model: &SearchModel) -> CompileResult {
    let shape = LatticeShape::new([WIDTH as u32, HEIGHT as u32]);
    compile_term_with_schedule(pressure().term(), shape, model).expect("compile")
}

fn samples(compiled: &CompileResult) -> Vec<u32> {
    let origin = [0.5f32, 0.5];
    let uniforms: [f32; 0] = [];
    let ctx: [*const f32; 2] = [uniforms.as_ptr(), origin.as_ptr()];
    let mut out = vec![0.0f32; WIDTH * HEIGHT];
    // SAFETY: the kernel reads no table and no uniform but the origin, which
    // outlives the call, and stores WIDTH x HEIGHT samples at this pitch.
    unsafe { compiled.code.call(ctx.as_ptr(), out.as_mut_ptr()) };
    out.into_iter().map(f32::to_bits).collect()
}

#[test]
fn a_repriced_carry_moves_registers_and_no_value() {
    let stock = platform_search_model();
    let held = compile(stock);
    // A body that keeps every register leaves a loop none to carry in.
    let none = stock
        .reweighted([(("allocation.vector_reserve", "fixed"), 32)])
        .expect("a row of the table");
    let spilled = compile(&none);
    assert_ne!(held.code.as_bytes(), spilled.code.as_bytes());
    assert_eq!(samples(&held), samples(&spilled));
}

#[test]
fn every_allocator_score_replays_from_the_exported_table() {
    let stock = platform_search_model();
    let table = stock.coefficients();
    let rows = Arc::new(Mutex::new(BTreeSet::new()));
    let seen = Arc::clone(&rows);
    let traced = stock.clone().observe(move |o| {
        let row = o.site.row();
        if !row.starts_with("allocation.") {
            return;
        }
        let score: u128 = o
            .columns
            .iter()
            .zip(o.inputs)
            .map(|(&column, &x)| x * u128::from(table[&(row, column)]))
            .sum();
        assert_eq!(score, o.score, "{:?}", o.site);
        seen.lock().unwrap().insert(row);
    });
    // Observing changes no choice.
    let quiet = compile(stock);
    assert_eq!(quiet.code.as_bytes(), compile(&traced).code.as_bytes());
    let expected = BTreeSet::from([
        "allocation.carry",
        "allocation.evict",
        "allocation.evict_tie",
        "allocation.general_reserve",
        "allocation.opmask_reserve",
        "allocation.vector_reserve",
        "allocation.carry_tie",
        "allocation.evict_order",
        "allocation.register",
        "allocation.reuse",
        "allocation.materialize",
        "allocation.rematerialize",
        "allocation.narrow_slot",
        "allocation.store_order",
        "allocation.read_order",
    ]);
    let seen = rows.lock().unwrap();
    assert!(
        expected.is_subset(&seen),
        "missing rows: {:?}",
        expected.difference(&seen).collect::<Vec<_>>()
    );
}

#[test]
fn the_allocator_counts_an_unknown_fold_as_extraction_does() {
    let n = Uniform::new(7.0).kernel();
    let sum = Kernel::over_values(Monoid::SUM, &Kernel::constant(0.0), &n, |k| {
        k.mul(&Kernel::x())
    });
    let estimates = |model: &SearchModel| -> BTreeSet<u64> {
        let shape = LatticeShape::new([crate::codegen::PLATFORM_LANES.get(), 1]);
        let compiled = compile_term_with_schedule(sum.term(), shape, model).expect("compile");
        let estimated = |t: &Trips| match t {
            Trips::Estimated(trips) => Some(*trips),
            Trips::Known(_) => None,
        };
        compiled
            .traffic
            .trips
            .iter()
            .filter_map(estimated)
            .collect()
    };
    let stock = platform_search_model();
    assert_eq!(estimates(stock), BTreeSet::from([32]));
    let tripled = stock
        .reweighted([(("costs.extraction.trips", "prior"), 3)])
        .expect("a row of the table");
    assert_eq!(estimates(&tripled), BTreeSet::from([96]));
}

#[test]
fn allocation_reprices_real_placements_without_changing_samples() {
    let stock = platform_search_model();
    let baseline = compile(stock);
    for (row, column, weight) in [
        ("allocation.register", "reverse", 2),
        ("allocation.reuse", "dying", 2),
        ("allocation.reuse", "home", 2),
        ("allocation.carry_tie", "reverse", 2),
        ("allocation.rematerialize", "fixed", 1),
    ] {
        let model = stock.reweighted([((row, column), weight)]).unwrap();
        let trial = compile(&model);
        assert_eq!(samples(&baseline), samples(&trial), "{row}.{column}");
        assert_ne!(
            baseline.code.as_bytes(),
            trial.code.as_bytes(),
            "{row}.{column}"
        );
    }
}

#[test]
fn allocation_reverses_independent_orders_together() {
    let stock = platform_search_model();
    let table = stock.coefficients();
    let trial = stock
        .reweighted(
            table
                .keys()
                .copied()
                .filter(|(row, col)| row.starts_with("allocation.") && *col == "reverse")
                .map(|key| (key, 2)),
        )
        .unwrap();
    assert_eq!(samples(&compile(stock)), samples(&compile(&trial)));
}

#[test]
fn narrow_addresses_change_on_an_actual_general_spill() {
    let model = platform_search_model()
        .reweighted([(("allocation.general_reserve", "fixed"), 32)])
        .unwrap();
    let trial = model
        .reweighted([(("allocation.narrow_slot", "reverse"), 2)])
        .unwrap();
    let low = compile(&model);
    let high = compile(&trial);
    assert_eq!(samples(&low), samples(&high));
    assert_ne!(low.code.as_bytes(), high.code.as_bytes());
}

#[test]
fn nested_folds_keep_their_values_when_allocation_orders_change() {
    let x = Kernel::x();
    let y = Kernel::y();
    let field = Kernel::over(Monoid::SUM, 1..5, |i| {
        let row = y.add(i).sqrt();
        Kernel::over(Monoid::SUM, 2..8, |j| {
            let threshold = row.mul(j);
            x.lt(&threshold).select(x.add(&row), x.mul(&threshold))
        })
    });
    let shape = LatticeShape::new([WIDTH as u32, HEIGHT as u32]);
    let run = |prices| samples(&compile_term_with_schedule(field.term(), shape, prices).unwrap());
    let stock = platform_search_model();
    let trial = stock
        .reweighted(
            stock
                .coefficients()
                .keys()
                .copied()
                .filter(|(row, col)| row.starts_with("allocation.") && *col == "reverse")
                .map(|key| (key, 2))
                .chain([
                    (("allocation.reuse", "home"), 2),
                    (("allocation.rematerialize", "fixed"), 1),
                ]),
        )
        .unwrap();
    assert_eq!(run(stock), run(&trial));
}

#[test]
fn definition_priorities_and_named_coefficients_reach_the_same_emitter() {
    use crate::search::egraph::decision::Site;
    let model = platform_search_model();
    let forced = model.clone().with_scheduler(|batch| {
        if let Site::Rematerialize(value) = batch[0].site {
            assert_eq!(batch.len(), 2);
            assert_eq!(batch[1].site, Site::Materialize(value));
            assert_eq!(batch[0].inputs, batch[1].inputs);
            return vec![1, 0];
        }
        batch.iter().map(|r| r.score).collect()
    });
    let weighted = model
        .reweighted([(("allocation.rematerialize", "fixed"), 1)])
        .expect("definition prices");
    let [a, b, c] = [model, &forced, &weighted].map(compile);
    assert_ne!(a.code.as_bytes(), b.code.as_bytes());
    assert_eq!(b.code.as_bytes(), c.code.as_bytes());
    assert_eq!(b.traffic, c.traffic);
    assert_eq!(samples(&a), samples(&b));
}

#[test]
fn local_allocation_prices_reach_register_selection() {
    let stock = platform_search_model();
    let neutral = stock.clone().with_fixed_focus(|_, _| vec![]);
    let edits = [
        (("allocation.register", "number"), 0),
        (("allocation.register", "reverse"), 1),
    ];
    let trial = stock.clone().with_fixed_focus(move |scope, probe| {
        if scope != "allocation" {
            return vec![];
        }
        assert!(probe(&[]).is_some());
        edits.to_vec()
    });
    let reference = compile(stock);
    let local = compile(&trial);
    assert_eq!(reference.code.as_bytes(), compile(&neutral).code.as_bytes());
    assert_eq!(
        local.code.as_bytes(),
        compile(&stock.reweighted(edits).unwrap()).code.as_bytes()
    );
    assert_ne!(reference.code.as_bytes(), local.code.as_bytes());
    assert_eq!(samples(&reference), samples(&local));
}
