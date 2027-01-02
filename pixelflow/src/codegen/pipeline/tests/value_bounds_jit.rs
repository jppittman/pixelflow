//! A fold whose bound is a value runs, on every tier, and computes its fold or
//! NaN: never a hang, never a trip count converted to an integer, never a read
//! past a buffer (docs/language/2026-10-20-a-bound-is-a-value.md, L2 and L5).
//!
//! For a bound `v` at run time, `v` is a count when `0 <= v <= 2^24` and
//! `floor(v) == v`. Then the fold is `⊕_{k ∈ [lo, hi)}`, the monoid's identity
//! over a range that runs backwards; and for any other `v` — a fraction, a
//! negative, NaN, an infinity, `2^24 + 2` — the fold is NaN.
//!
//! A kernel runs two ways. `run_raw` compiles the arena as written, through
//! `emit::compile`: the loops are the ones written, and the guard and the
//! allocator are what is under test. `run_linked` goes through
//! `jit_cache::compile`, the optimizer first: it may peel a fold or factor an
//! invariant operand out of it, and the answer must not change.

#![cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]

use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::Duration;

use crate::codegen::emit::{self, EmitTraffic, Trips};
use crate::codegen::isa::Isa;
use crate::codegen::jit_cache;
use crate::ir::arena::UniformDecl;
use crate::ir::fold::{Binder, Bound, Monoid};
use crate::ir::{ExprArena, ExprId, Kernel, LatticeShape, OpKind, Uniform};

/// Wide enough for a main column fold at every lane count (4, 8 and 16), and
/// several rows so the row fold is a loop around the columns.
const SHAPE: LatticeShape = LatticeShape::new([64, 4]);

/// Where the lattice's sample `(0, 0)` lies: integers, so every sample is.
const ORIGIN: [f32; 2] = [0.0, 0.0];

/// The most a test waits for a kernel before it calls it a hang.
const HANG: Duration = Duration::from_secs(60);

/// `2^24`, the largest count: the last integer to which an `f32` names every
/// integer.
const TOP: f32 = 16_777_216.0;

/// One value of each kind that names no count: past `2^24`, NaN, a fraction, a
/// negative, both infinities and a huge finite one. No subnormal: whether one
/// reads as 0 depends on the thread's denormal mode, not on the guard.
const OUTSIDE: [f32; 7] = [
    TOP + 2.0,
    f32::NAN,
    2.5,
    -1.0,
    f32::INFINITY,
    f32::NEG_INFINITY,
    1e30,
];

/// What a uniform's default stands for where it is not finite. The front door
/// refuses these; the guard under test is what stands behind it, so the block
/// [`held`] builds hands them to the compiled code.
const STAND_INS: [(f32, f32); 3] = [
    (-1e31, f32::NAN),
    (-2e31, f32::INFINITY),
    (-3e31, f32::NEG_INFINITY),
];

/// A uniform the compiled code is to read as `v`.
fn holding(v: f32) -> Uniform {
    let same = |other: f32| other == v || (other.is_nan() && v.is_nan());
    let stand_in = STAND_INS.iter().find(|(_, meant)| same(*meant));
    Uniform::new(stand_in.map_or(v, |(finite, _)| *finite))
}

/// The value a declaration made by [`holding`] is to be read as.
fn held(decl: &UniformDecl) -> f32 {
    let value = decl.default.expect("a value");
    let stand_in = STAND_INS.iter().find(|(finite, _)| *finite == value);
    stand_in.map_or(value, |(_, meant)| *meant)
}

/// A per-call count: a uniform holding `v`.
fn count(v: f32) -> Kernel {
    holding(v).kernel()
}

/// `0` as a bound.
fn zero() -> Kernel {
    Kernel::constant(0.0)
}

/// Run `f` on a thread and wait for it a minute: a fold that hangs is a failed
/// assertion, not a CI timeout. A panic in `f` is the caller's panic, with its
/// message.
fn within<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        if let Err(gone) = tx.send(f()) {
            panic!("the test stopped listening before its kernel returned: {gone}");
        }
    });
    match rx.recv_timeout(HANG) {
        Ok(value) => value,
        Err(RecvTimeoutError::Timeout) => {
            panic!("a fold whose bound is outside its domain never hangs: no answer in {HANG:?}")
        }
        Err(RecvTimeoutError::Disconnected) => match worker.join() {
            Err(panic) => std::panic::resume_unwind(panic),
            Ok(()) => unreachable!("a worker that sent its answer is not disconnected"),
        },
    }
}

/// `arena` compiled as written at `shape`, called with `block` as its uniform
/// block, and the plane it fills with the traffic the compile counted.
fn run_arena(
    arena: &ExprArena,
    root: ExprId,
    shape: LatticeShape,
    block: &[f32],
) -> (Vec<f32>, EmitTraffic) {
    let compiled =
        crate::codegen::pipeline::compile(arena, root, shape).expect("the kernel compiles");
    (call(&compiled.code, block, shape), compiled.traffic)
}

/// The plane `code` fills at `shape`, its uniform block `block`.
fn call(code: &emit::CompiledKernel, block: &[f32], shape: LatticeShape) -> Vec<f32> {
    let [width, height] = shape.extent().map(|n| n as usize);
    let mut out = vec![f32::NAN; width * height];
    // No buffers: the uniform block, then the origin's.
    let ctx: [*const f32; 2] = [block.as_ptr(), ORIGIN.as_ptr()];
    // SAFETY: the kernels here declare no buffer, `ctx` holds the uniform
    // block they were linked against and the origin block, each live for the
    // call, and `out` is the whole plane of the extent they were compiled at.
    unsafe { code.call(ctx.as_ptr(), out.as_mut_ptr()) };
    out
}

/// `kernel` as written, with the uniforms at their defaults.
fn run_raw(kernel: &Kernel, shape: LatticeShape) -> (Vec<f32>, EmitTraffic) {
    let mut arena = ExprArena::new();
    let root = arena.splice_term(kernel.term());
    let block: Vec<f32> = arena.uniforms().iter().map(held).collect();
    run_arena(&arena, root, shape, &block)
}

/// `kernel` through the optimizer and the shape-keyed cache, with the uniforms
/// at their defaults in the link's order.
fn run_linked(kernel: &Kernel, shape: LatticeShape) -> Vec<f32> {
    let linked = jit_cache::compile(kernel, shape).expect("the kernel compiles");
    let block: Vec<f32> = linked.uniforms.iter().map(held).collect();
    call(&linked.kernel, &block, shape)
}

/// What a sample's `(x, y)` is, at `(col, row)`.
fn at(shape: LatticeShape, i: usize) -> (f32, f32) {
    let width = shape.extent()[0] as usize;
    (
        ORIGIN[0] + (i % width) as f32,
        ORIGIN[1] + (i / width) as f32,
    )
}

/// A built kernel's answer on both paths, labelled, each inside the watchdog.
fn both(
    shape: LatticeShape,
    build: impl Fn() -> Kernel + Send + Copy + 'static,
) -> [(&'static str, Vec<f32>); 2] {
    [
        ("as written", within(move || run_raw(&build(), shape).0)),
        ("optimized", within(move || run_linked(&build(), shape))),
    ]
}

#[track_caller]
fn assert_nan_plane<const PATHS: usize>(
    shape: LatticeShape,
    planes: [(&'static str, Vec<f32>); PATHS],
    context: &str,
) {
    for (path, plane) in planes {
        assert_eq!(
            plane.len(),
            (shape.extent()[0] * shape.extent()[1]) as usize
        );
        for (i, &got) in plane.iter().enumerate() {
            let (x, y) = at(shape, i);
            assert!(
                got.is_nan(),
                "{context} ({path}) at ({x}, {y}): got {got}, want NaN"
            );
        }
    }
}

/// `Σ_{k<n} (X + k)`, one program for every `n`.
fn sum_of_x_plus_k(n: f32) -> Kernel {
    Kernel::over_values(Monoid::SUM, &zero(), &count(n), |k| Kernel::x().add(k))
}

/// Outside the domain the fold is NaN, and the loop is not entered. Unguarded,
/// a `hi` of `+∞`, `1e30` or `2^24 + 2` stalls an `f32` counter at `2^24` for
/// ever, on every tier. A NaN `hi` hangs it too where the latch's compare is
/// ordered (NEON's `FCMGE`); x86's is unordered, so a NaN end exits after one
/// trip there. The watchdog turns a hang into a failure.
#[test]
fn a_count_outside_the_domain_is_nan_and_never_hangs() {
    for n in OUTSIDE {
        let planes = both(SHAPE, move || sum_of_x_plus_k(n));
        assert_nan_plane(SHAPE, planes, &format!("n = {n}"));
    }
}

/// A value `lo` outside the domain beside a literal `hi` is NaN too, and the
/// loop is not entered: the guard tests `lo` although `hi` is a count already.
/// Unguarded, `-∞` hangs on every tier, for `-∞ + 1` never reaches `9`. A NaN
/// `lo` hangs too where the latch's compare is ordered (NEON), and exits after
/// one trip on x86, where it is unordered.
#[test]
fn a_value_lo_outside_the_domain_is_nan_and_never_hangs() {
    for lo in OUTSIDE {
        let planes = both(SHAPE, move || {
            Kernel::over_values(Monoid::SUM, &count(lo), &Kernel::constant(9.0), |k| {
                Kernel::x().add(k)
            })
        });
        assert_nan_plane(SHAPE, planes, &format!("[{lo}, 9)"));
    }
}

/// A pair of two values, one outside the domain and the other in it, is NaN
/// whichever end is outside: each end is tested, not only the nearer one.
#[test]
fn a_pair_with_one_value_outside_the_domain_is_nan() {
    for outside in OUTSIDE {
        let planes = both(SHAPE, move || {
            Kernel::over_values(Monoid::SUM, &count(outside), &count(9.0), |k| {
                Kernel::x().add(k)
            })
        });
        assert_nan_plane(SHAPE, planes, &format!("[{outside}, 9)"));

        let planes = both(SHAPE, move || {
            Kernel::over_values(Monoid::SUM, &count(3.0), &count(outside), |k| {
                Kernel::x().add(k)
            })
        });
        assert_nan_plane(SHAPE, planes, &format!("[3, {outside})"));
    }
}

/// `2^24 + 1` is not a case: no `f32` names it, and `16777217.0` rounds to
/// `2^24`, which is a count.
#[test]
fn the_f32_nearest_two_to_the_24_plus_one_is_two_to_the_24() {
    assert_eq!(16_777_217.0f32, TOP);
}

/// A bound a rule or a hand made from a real that names no count is kept a
/// value, not refused (the arena's `push_reduce`), and its guard makes the
/// fold NaN rather than a panic.
#[test]
fn a_literal_a_rule_made_outside_the_domain_is_nan() {
    let mut a = ExprArena::new();
    let binder = Binder::from_slot(0).expect("slot 0 exists");
    let (x, k) = (a.push_var(0), a.push_var(binder.var()));
    let body = a.push_binary(OpKind::Add, x, k);
    let hi = a.push_const(2.5);
    let root = a.push_monoid_fold(
        (Monoid::SUM, binder),
        [Bound::Lit(0), Bound::Value(hi)],
        body,
    );
    let (plane, _) = within(move || run_arena(&a, root, SHAPE, &[]));
    assert!(plane.iter().all(|v| v.is_nan()), "{plane:?}");
}

/// More values live at once than any tier's vector file holds.
const WALL: u32 = 48;

/// What the compile counted for `kernel` as written at [`SHAPE`], and the
/// frame it needed.
fn traffic_of(kernel: &Kernel) -> (EmitTraffic, u64) {
    let compiled =
        crate::codegen::pipeline::compile_term(kernel.term(), SHAPE).expect("the kernel compiles");
    (compiled.traffic, compiled.frame_bytes)
}

/// What compiling `kernel` for an explicit `target` counted at [`SHAPE`].
fn traffic_for(kernel: &Kernel, target: crate::codegen::isa::Target) -> (EmitTraffic, u64) {
    let (machine, _) = super::super::RowEmitter {
        target,
        model: target.search_model(),
    }
    .machine(kernel.term(), SHAPE, None)
    .expect("the kernel compiles");
    (machine.traffic, machine.frame_bytes)
}

/// How many lanes one batch of the column fold holds on `target`.
fn x_batches_for(target: crate::codegen::isa::Target) -> u64 {
    let lanes = u64::from(emit::lanes(target.isa()).get());
    let [width, _] = SHAPE.extent().map(u64::from);
    assert!(width.is_multiple_of(lanes));
    width / lanes
}

/// How many lanes one batch of the column fold holds on this host.
fn lanes() -> u64 {
    u64::from(crate::codegen::PLATFORM_LANES.get())
}

/// An X-only reduction is shared across rows. Its enclosing scope
/// visits each full batch once. The inner store still visits every row.
fn x_batches() -> u64 {
    let [width, _] = SHAPE.extent().map(u64::from);
    assert!(width.is_multiple_of(lanes()));
    width / lanes()
}

/// The scope of `traffic` whose body runs `trips` times per call. A value
/// bound and its literal twin have one nest, so a scope found in the twin,
/// where every count is known, names the same fold in both. A scope is found by
/// how often it runs and not by being the most run: which fold runs most
/// depends on the lane count.
#[track_caller]
fn scope_running(traffic: &EmitTraffic, trips: u64) -> usize {
    let mut running =
        (0..traffic.trips.len()).filter(|&at| traffic.trips[at] == Trips::Known(trips));
    match (running.next(), running.next()) {
        (Some(scope), None) => scope,
        _ => panic!(
            "exactly one scope runs {trips} times per call: {:?}",
            traffic.trips
        ),
    }
}

/// The wall over `hi` trips when `hi` is a count, and over a literal seven
/// when it is `None`: the kernel a value bound is compared with.
///
/// The body reads `WALL` loop-invariant non-rematerializable values (`X + m`)
/// twice each so they outbid `hi` (read once at the latch) and fill every
/// carried vector register on every tier, forcing `hi` into a stack slot.
fn the_wall_over(hi: Option<f32>) -> Kernel {
    let body = |k: &Kernel| {
        let terms: Vec<Kernel> = (0..WALL)
            .map(|m| {
                let invariant = Kernel::x().add(&Kernel::constant((m + 1) as f32));
                invariant.add(k).mul(&invariant)
            })
            .collect();
        let chain = |terms: &[Kernel]| {
            terms[1..]
                .iter()
                .fold(terms[0].clone(), |acc, term| acc.add(term))
        };
        let reversed: Vec<Kernel> = terms.iter().rev().cloned().collect();
        chain(&terms).add(&chain(&reversed))
    };
    // Keep both counters in the same register file. A dynamic start
    // excludes integer induction even when the end is a literal, so the
    // only change in the latch is whether its end must be reloaded.
    let end = hi.map_or_else(|| Kernel::constant(7.0), count);
    Kernel::over_values(Monoid::SUM, &count(0.0), &end, body)
}

/// A value `hi` that the allocator does not keep in a register across the
/// loop is reloaded at every latch: the latch's compare reads a register, so
/// it is one load in the fold's scope per trip. A literal `hi` is a constant
/// the allocator places again at its read, and costs none.
#[test]
fn a_bound_that_is_not_carried_is_reloaded_at_every_latch() {
    let (value, _) = traffic_of(&the_wall_over(Some(7.0)));
    let (literal, _) = traffic_of(&the_wall_over(None));
    let mut dynamic = (0..literal.trips.len()).filter(|&i| literal.trips[i].known().is_none());
    let reduction = dynamic.next().expect("a fold with a dynamic start");
    assert_eq!(dynamic.next(), None, "exactly one fold has a value bound");
    let fold = |t: &EmitTraffic| t.scopes[reduction];
    assert_eq!(
        fold(&value).loads,
        fold(&literal).loads + 1,
        "the fold's scope reloads its end once more than a literal's"
    );
    assert_eq!(
        value.trips[reduction].known(),
        None,
        "the loop's trips are an estimate: {:?}",
        value.trips
    );
}

/// A guard whose masks are the call's but whose fold is the column's: its two
/// masks are computed once, live across every batch, and are read again by
/// the guard's two `If`s in each, on every tier. Where they live between
/// batches is the tier's: the opmask file (AVX-512) has no register to keep
/// them in, so each batch reloads them and the frame grows by the slots they
/// live in, narrow ones among them; NEON's vector file keeps them resident.
#[test]
fn a_guard_computed_once_per_call_is_read_again_in_every_batch() {
    let over = |hi: Option<f32>| match hi {
        Some(n) => Kernel::x().mul(&sum_of_x_plus_k(n)),
        None => Kernel::x().mul(&Kernel::sum_over(7, |k| Kernel::x().add(k))),
    };
    let (value, _) = traffic_of(&over(Some(7.0)));
    let (literal, _) = traffic_of(&over(None));
    let batch = scope_running(&literal, x_batches());
    assert_eq!(value.trips[batch], literal.trips[batch]);
    let column = |t: &EmitTraffic| t.scopes[batch];
    assert_eq!(
        column(&value).instructions,
        column(&literal).instructions + 2,
        "the column fold's every batch runs the guard's two selects, one per mask: \
         {:?} against {:?}",
        column(&value),
        column(&literal)
    );
    let avx512 = Isa::Avx512.guaranteed();
    let (value, value_frame) = traffic_for(&over(Some(7.0)), avx512);
    let (literal, literal_frame) = traffic_for(&over(None), avx512);
    let batch = scope_running(&literal, x_batches_for(avx512));
    assert_eq!(value.trips[batch], literal.trips[batch]);
    let column = |t: &EmitTraffic| t.scopes[batch];
    assert!(
        column(&value).loads > column(&literal).loads,
        "each batch reads the opmasks back: {:?} against {:?}",
        column(&value),
        column(&literal)
    );
    assert!(
        value_frame > literal_frame,
        "the opmasks are slots in the frame: {value_frame} against {literal_frame}"
    );
}

/// `Y·Σ_{k<n} (Y + k)`: a fold that reads `Y` alone, so it sits in the row fold.
fn y_times_a_sum_over_y(n: f32) -> Kernel {
    Kernel::y().mul(&Kernel::over_values(Monoid::SUM, &zero(), &count(n), |k| {
        Kernel::y().add(k)
    }))
}

/// The same guard around a fold that reads `Y` alone sits in the row fold: its
/// two selects run once per row, and the column fold, which runs in every
/// batch, gains nothing. A guard goes where its fold goes, not to the column
/// fold by default.
#[test]
fn a_guard_around_a_fold_that_reads_only_y_is_the_row_folds() {
    let over = |hi: Option<f32>| match hi {
        Some(n) => y_times_a_sum_over_y(n),
        None => Kernel::y().mul(&Kernel::sum_over(7, |k| Kernel::y().add(k))),
    };
    let (value, _) = traffic_of(&over(Some(7.0)));
    let (literal, _) = traffic_of(&over(None));

    // The row fold runs once per row and the column fold once per batch of
    // each. The fold over `k` runs seven times in every row, so a wide enough
    // batch makes it, and not the column fold, the nest's most-run scope.
    let rows = u64::from(SHAPE.extent()[1]);
    let row = scope_running(&literal, rows);
    // A row-only reduction leaves a flat column loop. Measure its grouping
    // with a plain field so the test is independent of the target schedule.
    let (plain, _) = traffic_of(&Kernel::y());
    let grouped_trips = match plain
        .trips
        .iter()
        .copied()
        .filter(|t| !matches!(t, Trips::Known(n) if *n == 1 || *n == rows))
        .collect::<Vec<_>>()
        .as_slice()
    {
        [Trips::Known(n)] => *n,
        _ => panic!("expected one flat column loop: {:?}", plain.trips),
    };
    let column = scope_running(&literal, grouped_trips);
    assert_eq!(value.trips[column], Trips::Known(grouped_trips));
    assert_eq!(value.trips[row], Trips::Known(rows), "{:?}", value.trips);

    assert_eq!(
        value.scopes[row].instructions,
        literal.scopes[row].instructions + 2,
        "the row fold runs the guard's two selects, one per mask: {:?} against {:?}",
        value.scopes[row],
        literal.scopes[row]
    );
    assert_eq!(
        value.scopes[column].instructions, literal.scopes[column].instructions,
        "the column fold, run in every batch, runs none of the guard: {:?} against {:?}",
        value.scopes[column], literal.scopes[column]
    );
}

/// A guard around a fold that reads an enclosing fold's index sits in that
/// fold's scope, once per trip of it, although the fold also reads `X`:
/// `Σ_{i<8} Σ_{j<8} (X + j + i)` with the inner count a value, against its
/// literal twin. The enclosing fold's scope gains the guard's two selects, and
/// where the masks cannot stay in registers across its trips (AVX-512's
/// opmasks), the reloads; the horizontal batch loop gains
/// nothing.
#[test]
fn a_guard_around_a_fold_that_reads_an_enclosing_index_is_that_folds() {
    const OUTER: u32 = 8;
    let over = |inner: Option<f32>| {
        Kernel::sum_over(OUTER, |i| match inner {
            Some(n) => Kernel::over_values(Monoid::SUM, &zero(), &count(n), |j| {
                Kernel::x().add(j).add(i)
            }),
            None => Kernel::sum_over(8, |j| Kernel::x().add(j).add(i)),
        })
    };
    let (value, _) = traffic_of(&over(Some(8.0)));
    let (literal, _) = traffic_of(&over(None));

    let column = scope_running(&literal, x_batches());
    let outer = scope_running(&literal, x_batches() * u64::from(OUTER));
    assert_eq!(
        value.trips[outer], literal.trips[outer],
        "the enclosing fold is the same loop: {:?} against {:?}",
        value.trips, literal.trips
    );

    assert_eq!(
        value.scopes[outer].instructions,
        literal.scopes[outer].instructions + 2,
        "the enclosing fold runs the guard's two selects, one per mask, in every trip: \
         {:?} against {:?}",
        value.scopes[outer],
        literal.scopes[outer]
    );
    assert_eq!(
        value.scopes[column].instructions, literal.scopes[column].instructions,
        "the column fold, run in every batch, runs none of the guard: {:?} against {:?}",
        value.scopes[column], literal.scopes[column]
    );
    let avx512 = Isa::Avx512.guaranteed();
    let (value, _) = traffic_for(&over(Some(8.0)), avx512);
    let (literal, _) = traffic_for(&over(None), avx512);
    let outer = scope_running(&literal, x_batches_for(avx512) * u64::from(OUTER));
    assert!(
        value.scopes[outer].loads > literal.scopes[outer].loads,
        "each trip reads the opmasks back: {:?} against {:?}",
        value.scopes[outer],
        literal.scopes[outer]
    );
}

/// `Σ_{k ∈ [0 < u, 3)} (X + k)`, written by hand: the low bound is the mask
/// `0 < u`, which `Kernel::over_values` takes no spelling of.
fn a_fold_that_starts_at_a_mask() -> (ExprArena, ExprId) {
    let mut a = ExprArena::new();
    let slot = a.declare_uniform(Uniform::new(5.0).decl());
    let uniform = a.push_uniform(slot);
    let zero = a.push_const(0.0);
    let positive = a.push_binary(OpKind::Lt, zero, uniform);
    let binder = Binder::from_slot(0).expect("slot 0 exists");
    let (x, k) = (a.push_var(0), a.push_var(binder.var()));
    let body = a.push_binary(OpKind::Add, x, k);
    let root = a.push_monoid_fold(
        (Monoid::SUM, binder),
        [Bound::Value(positive), Bound::Lit(3)],
        body,
    );
    (a, root)
}

/// A bound of sort `Mask` is refused at construction time (`push_fold`).
#[test]
#[should_panic(expected = "type error in Reduce")]
fn a_bound_that_is_a_mask_is_refused_by_name() {
    let (a, root) = a_fold_that_starts_at_a_mask();
    let _refused = crate::codegen::pipeline::compile(&a, root, SHAPE);
}

/// The cache's entry cannot even receive a mask bound because `push_fold` refuses it.
#[test]
#[should_panic(expected = "type error in Reduce")]
fn a_mask_bound_adopted_whole_is_refused_by_name_through_the_cache() {
    let (a, root) = a_fold_that_starts_at_a_mask();
    let _refused = jit_cache::compile(&Kernel::from_parts(a, root), SHAPE);
}

/// A select between two masks has sort `Mask` and is now refused as a fold
/// bound at construction time.
#[test]
#[should_panic(expected = "type error in Reduce")]
fn a_select_between_masks_is_refused_as_a_fold_bound() {
    let mut a = ExprArena::new();
    let slot = a.declare_uniform(Uniform::new(5.0).decl());
    let uniform = a.push_uniform(slot);
    let (zero, one) = (a.push_const(0.0), a.push_const(1.0));
    let positive = a.push_binary(OpKind::Lt, zero, uniform);
    let above_one = a.push_binary(OpKind::Lt, one, uniform);
    let hi = a.push_ternary(OpKind::If, positive, positive, above_one);
    let binder = Binder::from_slot(0).expect("slot 0 exists");
    let (x, k) = (a.push_var(0), a.push_var(binder.var()));
    let body = a.push_binary(OpKind::Add, x, k);
    a.push_monoid_fold(
        (Monoid::SUM, binder),
        [Bound::Lit(0), Bound::Value(hi)],
        body,
    );
}
