//! A record whose fields share one decision tabulates, and each field gets
//! the value its side of that decision holds.
//!
//! The CPU record path names a mask two outputs both read
//! (`lattice/manifold/record.rs`, `split`) so every use extracts the same
//! optimization unit. The name is a `Ref`, minted from a kernel that lives
//! only for the loop iteration that made it. `KernelStore` holds an entry
//! only while something owns it, so the open arena the `Ref` was spliced into
//! has to be that owner: when it was not, every multi-output record with a
//! shared mask panicked in `expand_refs` with "names no interned kernel".
//!
//! This lives in `pixelflow-core` because the claim is about the compiled
//! record, and the store and the arena are `pixelflow-ir`'s.

#![cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]

use pixelflow_core::{Kernel, Lattice, LatticeKernel, Record, RecordField, RecordKernel};
use pixelflow_ir::{ExprArena, KernelStore};

#[derive(Clone, Copy)]
struct Pair;

impl Record for Pair {
    const FIELDS: &'static [&'static str] = &["first", "second"];
}

const FIRST: RecordField<Pair> = RecordField::new(0);
const SECOND: RecordField<Pair> = RecordField::new(1);
const WIDTH: usize = 6;
const SPLIT_AT: f32 = 3.0;

/// The record `(first, second)` holding the same two constants everywhere.
fn constant_pair(first: f32, second: f32) -> RecordKernel<Pair> {
    let mut arena = ExprArena::new();
    let roots = [arena.push_const(first), arena.push_const(second)];
    RecordKernel::from_parts(arena, &roots)
}

#[test]
fn a_mask_shared_by_two_outputs_survives_the_split() {
    let grid = Lattice::frame(WIDTH, 1);
    let table = {
        let mask = Kernel::x().lt(&Kernel::constant(SPLIT_AT));
        let record =
            RecordKernel::select(&mask, &constant_pair(1.0, 10.0), &constant_pair(2.0, 20.0));
        let program = record.prepare(&grid);
        grid.collapse(&program)
    };

    assert_eq!(table.project(FIRST).buffer(), [1., 1., 1., 2., 2., 2.]);
    assert_eq!(
        table.project(SECOND).buffer(),
        [10., 10., 10., 20., 20., 20.]
    );
    assert_eq!(
        KernelStore::stats().resident,
        0,
        "split() mask entry must be reclaimed once the prepared record drops"
    );
}
