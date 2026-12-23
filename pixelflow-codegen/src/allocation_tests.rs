//! The register allocator's prices are rows of the search model: a trial model
//! reaches it, its scores replay from the exported table, and a reprice moves
//! registers without moving a value.

use crate::emit::{CompileResult, Trips};
use crate::pipeline::compile_term_with_schedule;
use crate::platform_search_model;
use pixelflow_ir::{Kernel, LatticeShape, Monoid, Uniform};
use pixelflow_search::egraph::decision::{SearchModel, Site};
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
    unsafe { compiled.code.call(ctx.as_ptr(), out.as_mut_ptr(), WIDTH) };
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
        if !matches!(
            o.site,
            Site::Carry(..)
                | Site::VectorReserve
                | Site::GeneralReserve
                | Site::Evict(_)
                | Site::EvictTie(_)
        ) {
            return;
        }
        let row = o.site.row();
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
        "allocation.vector_reserve",
    ]);
    assert_eq!(*rows.lock().unwrap(), expected);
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
