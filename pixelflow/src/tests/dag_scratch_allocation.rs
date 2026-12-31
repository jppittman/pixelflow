//! Proves `Dag::scratch()` + `Node::descendants_in` amortize to zero
//! allocations across repeated walks — the whole reason `Scratch` exists
//! over the simpler `Node::descendants()`.
//!
//! Uses a thread-local counter inside a `#[global_allocator]` so concurrent
//! tests on other threads do not pollute the count.

use crate::ir::internal_test_support::scratch_allocation_fixture as build;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
}

fn record_alloc() {
    if COUNTING.try_with(Cell::get) == Ok(true) {
        ALLOCS
            .try_with(|count| count.set(count.get() + 1))
            .unwrap_or(());
    }
}

fn current_allocs() -> usize {
    ALLOCS.with(Cell::get)
}

struct Counting;
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        record_alloc();
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        record_alloc();
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static A: Counting = Counting;

#[test]
fn repeated_walks_do_not_allocate() {
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            COUNTING.with(|active| active.set(false));
        }
    }
    COUNTING.with(|active| active.set(true));
    let _guard = Guard;

    let g = build();
    let mut sc = g.scratch();
    let mut sink = 0usize;

    let mut previous_window: Option<usize> = None;
    let mut steady_state = None;
    for _ in 0..50 {
        let before = current_allocs();
        for _ in 0..1000 {
            sink += g.entry().descendants_in(&mut sc).count();
        }
        let window = current_allocs() - before;
        if previous_window == Some(window) {
            steady_state = Some(window);
            break;
        }
        previous_window = Some(window);
    }
    let steady_state = steady_state.unwrap_or_else(|| {
        panic!("descendants_in's allocations never stabilized across 50 windows of 1000 calls each")
    });

    assert_eq!(
        steady_state, 0,
        "descendants_in should settle at zero allocations per call, not {steady_state} per 1000"
    );

    // The allocating variant, for contrast.
    let before = current_allocs();
    for _ in 0..1000 {
        sink += g.entry().descendants().count();
    }
    let allocating = current_allocs() - before;
    assert!(
        allocating > steady_state + 100,
        "descendants() (fresh alloc per call) should cost far more than descendants_in \
         (reused scratch): allocating={allocating}, steady_state={steady_state}"
    );
    assert!(sink > 0);
}
