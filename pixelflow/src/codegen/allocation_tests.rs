//! The register allocator's prices are rows of the search model: a trial model
//! reaches it and its scores replay from the exported table.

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
        let shape = LatticeShape::new([1, 1]);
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
