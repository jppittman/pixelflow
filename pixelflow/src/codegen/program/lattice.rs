//! The CPU's factorization of the lattice: rows, batches and lanes.
//!
//! The lattice is the kernel's domain; how a backend walks it is the
//! backend's schedule (docs/language/2026-10-15-kernels-evaluate-kernels.md §3,
//! docs/codegen/2026-10-15-a-schedule-is-a-factorization.md). The CPU's walk
//! is a [`Traversal`] — three binders, an extent, and the tier's lane width —
//! and this module holds no arena node for it: [`Collapse`] only spells the
//! kernel's coordinates through the traversal's binders, and `Lower` writes
//! the loops themselves into the schedule ([`Traversal::pieces`]).
//!
//! ```text
//! collapse(f) = f(x0 + i + l, y0 + j)             i, j, l the traversal's binders
//! rows        = fold_{j∈[0,h)} (   fold_{i∈[0,w−r) step L} store L lanes
//!                                ; fold_{i∈[w−r,w−r+1)}    store r lanes )
//!                 (the first arm only when w − r > 0, the second only when r > 0,
//!                  the `;` only when both exist)
//! columns     = fold_{i∈[0,w) step L} fold_{j∈[0,h)} store L lanes     (r = 0)
//! ```
//!
//! `w × h` is the extent, `L` the lanes, `r = w % L`. This is the monadic
//! reading of the chunking law
//! `for_ [0,w) f = for_ [0,w−r) step L (\i -> for_ [0,L) (\l -> f(i+l))) >>
//! for_ [w−r] (\i -> for_ [0,r) (\l -> f(i+l)))`
//! (docs/archive/plans/2026-09-16-collapse-is-a-fold.md §2.1–§2.4).

use crate::codegen::error::CompileError;
use crate::codegen::pass::Pass;
use crate::codegen::program::Looping;
use crate::ir::ExprData;
use crate::ir::LatticeShape;
use crate::ir::arena::{COORD_AXES, ExprArena, ExprId};
use crate::ir::fold::Binder;
use crate::ir::kind::OpKind;
use crate::ir::variance::Variance;
pub(super) use crate::search::runtime::tiles::sweep::SweepOrder;

/// Maximum row width (in SIMD batches) for which dense 2D-to-1D contravariant
/// linearization beats per-row Y-invariant LICM when `W % L != 0`.
///
/// For `W < L`, 2D has zero full batches per row (zero Y-LICM benefit) and
/// wastes `(L - W) / L` lanes every row. For `L < W <= 16 * L` with `W % L != 0`,
/// eliminating `H` per-row tail stores outweighs the `(i % W, i / W)` index math.
/// For wider rows (e.g. `977 × 540`), keeping 2D preserves per-row Y-LICM across
/// hundreds of full batches per row.
const LINEARIZE_MAX_BATCHES: u32 = 16;

/// Contravariant linearization of a dense 2D `[width, rows]` domain onto a 1D
/// `[len, 1]` sweep via `(x, y) = (i % width, i / width)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Linearize {
    /// Original 2D row width `W` used to recover `(x, y) = (i % W, i / W)`.
    pub(crate) width: u32,
    /// 1D sweep length `N` (`W * H` exact, or `(W * H).next_multiple_of(L)` padded).
    pub(crate) len: u32,
}

/// Whether the caller owns the backing buffer and can round its length up to a
/// multiple of the active SIMD lane width.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum TailPadding {
    /// Caller-supplied slice of exact length `width * rows` (at most 1 tail).
    Exact,
    /// Library-owned buffer rounded up to a lane multiple (0 tails).
    Pad,
}

/// Strategy for a dense (`stride == width`) evaluation of a `[width, rows]` region.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum DensePlan {
    /// Keep the ordinary 2D `[width, rows]` traversal.
    Rows2D,
    /// Contravariantly linearize `[width, rows]` onto a 1D `[len, 1]` sweep.
    Linearize(Linearize),
    /// Pad a 1D `[width, 1]` sweep to `[padded_width, 1]` with no contramap.
    Pad1D(u32),
}

/// Decide whether a dense `[width, rows]` collapse should be linearized onto 1D
/// (and/or padded to a multiple of the active SIMD lane width `L` when the
/// caller owns the backing allocation).
#[must_use]
pub(crate) fn dense_plan([width, rows]: [u32; 2], padding: TailPadding) -> DensePlan {
    dense_plan_for_lanes([width, rows], crate::codegen::PLATFORM_LANES.get(), padding)
}

pub(crate) fn dense_plan_for_lanes(
    [width, rows]: [u32; 2],
    lanes: u32,
    padding: TailPadding,
) -> DensePlan {
    if width == 0 || rows == 0 || width.is_multiple_of(lanes) {
        return DensePlan::Rows2D;
    }
    let Some(total) = u64::from(width).checked_mul(u64::from(rows)) else {
        return DensePlan::Rows2D;
    };
    let target_len = match padding {
        TailPadding::Pad => total.next_multiple_of(u64::from(lanes)),
        TailPadding::Exact => total,
    };
    if target_len > crate::lattice::EXACT_F32_INDEX as u64 {
        return DensePlan::Rows2D;
    }
    let Ok(len) = u32::try_from(target_len) else {
        return DensePlan::Rows2D;
    };
    if rows == 1 {
        return if padding == TailPadding::Pad && len > width {
            DensePlan::Pad1D(len)
        } else {
            DensePlan::Rows2D
        };
    }
    if width <= LINEARIZE_MAX_BATCHES.saturating_mul(lanes) {
        DensePlan::Linearize(Linearize { width, len })
    } else {
        DensePlan::Rows2D
    }
}

/// Greatest `f32` value `r` such that `r <= 1.0 / width`.
///
/// For any `width <= 2^24`, `f64::from(r) * f64::from(width)` is exact (24 + 24
/// = 48 <= 53 significand bits), so a single downward ULP step guarantees
/// `r * width <= 1.0`. Consequently, for every integer `0 <= i < 2^24`,
/// `q0 = floor(fl(i * r))` satisfies `floor(i / width) - 1 <= q0 <= floor(i / width)`.
pub(crate) fn floor_recip_f32(width: u32) -> f32 {
    debug_assert!(width > 0);
    let mut r = (1.0f64 / f64::from(width)) as f32;
    if f64::from(r) * f64::from(width) > 1.0 {
        r = f32::from_bits(r.to_bits() - 1);
    }
    r
}

/// Contramap a legalized 2D `(X, Y)` expression onto a 1D linear index `Var(0)`
/// via exact `(x(i), y(i)) = (i % width, i / width)` for all `0 <= i < 2^24`.
///
/// Precondition: `legalize_front` (`expand_refs` and `lower_dwrt`) has already
/// run on `arena`, so no `Ref`, `Apply`, or `Dwrt` nodes remain.
pub(crate) fn contramap_linear_to_2d(arena: &mut ExprArena, root: ExprId, width: u32) -> ExprId {
    assert!(width > 0, "contramap_linear_to_2d: zero width");
    let i = arena.push_var(0);
    let (x, y) = if width == 1 {
        (arena.push_const(0.0), i)
    } else if width.is_power_of_two() {
        let wf = arena.push_const(width as f32);
        let inv_w = arena.push_const(1.0f32 / (width as f32));
        let prod = arena.push_binary(OpKind::Mul, i, inv_w);
        let y = arena.push_unary(OpKind::Floor, prod);
        let yw = arena.push_binary(OpKind::Mul, y, wf);
        let x = arena.push_binary(OpKind::Sub, i, yw);
        (x, y)
    } else {
        let wf = arena.push_const(width as f32);
        let inv_w = arena.push_const(floor_recip_f32(width));
        let one = arena.push_const(1.0);
        let prod = arena.push_binary(OpKind::Mul, i, inv_w);
        let q0 = arena.push_unary(OpKind::Floor, prod);
        let q0w = arena.push_binary(OpKind::Mul, q0, wf);
        let r0 = arena.push_binary(OpKind::Sub, i, q0w);
        let lt = arena.push_binary(OpKind::Lt, r0, wf);
        let q1 = arena.push_binary(OpKind::Add, q0, one);
        let r1 = arena.push_binary(OpKind::Sub, r0, wf);
        let y = arena.push_ternary(OpKind::If, lt, q0, q1);
        let x = arena.push_ternary(OpKind::If, lt, r0, r1);
        (x, y)
    };
    arena.substitute_vars_with(root, &[(0, x), (1, y)])
}

/// The domain a collapse tabulates a kernel over: its extent `[w, h]`, and
/// nothing else. Where a coordinate frame or offset is needed, it is a
/// contramap on the kernel itself.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Domain {
    /// Samples per axis, `[w, h]`: the two outer folds' trip counts.
    pub(crate) shape: LatticeShape,
}

/// How the CPU walks a lattice: the binders its row, column and lane loops
/// count with, the extent, and the lanes per batch.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Traversal {
    /// Outer sweep of the rectangular domain.
    pub(crate) order: SweepOrder,
    /// Coordinate convention of this traversal (`Callee` binds `lane` to an
    /// arbitrary caller vector rather than `[0, 1, ..., L-1]`).
    pub(super) coordinates: Coordinates,
    /// The row loop's binder.
    pub(crate) row: Binder,
    /// The column loop's binder.
    pub(crate) col: Binder,
    /// The lane binder: executed by lanes, never a loop counter.
    pub(crate) lane: Binder,
    /// Samples per axis, `[w, h]`.
    pub(crate) extent: [u32; COORD_AXES],
    /// Lanes per batch: the tier's width in `f32`s.
    pub(crate) lanes: u32,
}

/// One store loop of a [`Traversal`]'s row: the column fold's binder, stride
/// and range, and the lanes it stores per trip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Piece {
    /// The column loop: strided by the lane width for full batches.
    pub(crate) col: Looping,
    /// The column fold's range, `[lo, hi)`.
    pub(crate) range: [u64; 2],
    /// Lanes stored per trip: the batch, or the row's remainder.
    pub(crate) lanes: u32,
}

impl Traversal {
    /// The variance of the traversal's three binders together: what a value
    /// reads when it is read inside all three loops.
    pub(crate) fn variance(&self) -> Variance {
        [self.row, self.col, self.lane]
            .into_iter()
            .fold(Variance::CONST, |v, binder| {
                v.union(Variance::from_var(binder.var()))
            })
    }

    /// The column loops a row is, in order: the full batches, then the
    /// remainder. A loop exists only when it has trips: the batches when
    /// `w − r > 0`, the remainder when `r > 0`. When `w < L` there is no full
    /// batch, so the whole column is the remainder.
    ///
    /// # Panics
    ///
    /// If the lattice has no column, or no lane.
    pub(crate) fn pieces(&self) -> Vec<Piece> {
        assert!(self.lanes != 0, "a traversal needs a nonzero lane count");
        let width = u64::from(self.extent[0]);
        let lanes = u64::from(self.lanes);
        let remainder = width % lanes;
        let batches = (width > remainder).then(|| Piece {
            col: Looping::Sweep {
                binder: self.col,
                stride: lanes,
            },
            range: [0, width - remainder],
            lanes: self.lanes,
        });
        let tail = (remainder > 0).then(|| Piece {
            col: Looping::Sweep {
                binder: self.col,
                stride: 1,
            },
            range: [width - remainder, width - remainder + 1],
            lanes: remainder as u32,
        });
        let pieces: Vec<Piece> = batches.into_iter().chain(tail).collect();
        assert!(!pieces.is_empty(), "the lattice has no column");
        pieces
    }
}

/// A legalized kernel with the traversal that walks it: the arena holds only
/// the kernel, spelled through the traversal's binders.
pub(crate) struct Factored {
    pub(crate) arena: ExprArena,
    pub(crate) root: ExprId,
    pub(crate) traversal: Traversal,
}

/// An accepted product binds adjacent batches together. Independent
/// batches can instead be placed by the target's sweep matrix.
#[derive(Clone, Copy)]
pub(crate) enum Batches<'m> {
    Independent(&'m crate::search::egraph::decision::SearchModel),
    Product,
    /// Retain elected opaque applications at this target.
    Caller(&'m crate::search::egraph::decision::SearchModel),
    /// A single batch using the enclosing traversal's exact lane coordinates.
    Callee,
}

/// Choose a traversal and use [`bind`] to express the kernel's coordinates
/// through its binders. `lanes` is the width of the selected tier.
pub(crate) struct Collapse<'m> {
    pub(crate) batches: Batches<'m>,
    /// The extent and the origin.
    pub(crate) domain: Domain,
    /// Lanes per batch.
    pub(crate) lanes: u32,
}

impl Pass for Collapse<'_> {
    type Input = (ExprArena, ExprId);
    type Output = Factored;

    fn run(self, (mut arena, root): Self::Input) -> Result<Self::Output, CompileError> {
        assert!(self.lanes != 0, "collapse: lanes must be nonzero");
        let order = match self.batches {
            Batches::Product | Batches::Callee => SweepOrder::Rows,
            Batches::Caller(model) => {
                // The spatial work inventory needs operations from both sides.
                // Only the quote is expanded via `InliningLinker`. Bind the original names below.
                match crate::codegen::host_policy::inline_for_sweep_quote(&arena, root) {
                    Some((quote, value)) => {
                        model.sweep_order(&quote, value, self.domain.shape, self.lanes)
                    }
                    None => SweepOrder::Rows,
                }
            }
            Batches::Independent(model) => {
                model.sweep_order(&arena, root, self.domain.shape, self.lanes)
            }
        };
        let mode = match self.batches {
            Batches::Caller(_) => Coordinates::Caller,
            Batches::Callee => Coordinates::Callee,
            _ => Coordinates::Flat,
        };
        let (root, traversal) = bind(
            &mut arena,
            root,
            Sweep {
                domain: self.domain,
                lanes: self.lanes,
                order,
                mode,
            },
        );
        Ok(Factored {
            arena,
            root,
            traversal,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Coordinates {
    Flat,
    Caller,
    Callee,
}

#[cfg(test)]
fn collapse(
    arena: &mut ExprArena,
    root: ExprId,
    domain: Domain,
    lanes: u32,
    order: SweepOrder,
) -> (ExprId, Traversal) {
    bind(
        arena,
        root,
        Sweep {
            domain,
            lanes,
            order,
            mode: Coordinates::Flat,
        },
    )
}

/// One legal sweep of a domain in its particular ABI coordinate system.
struct Sweep {
    domain: Domain,
    lanes: u32,
    order: SweepOrder,
    mode: Coordinates,
}

/// Spell the kernel at `root` through a traversal's three binders and return
/// the new root with the traversal. No loop is built here; `Lower` writes them.
///
/// `f ↦ f.at(x0+i+l, y0+j)`. `x0`/`y0` are `domain.origin`, declared as
/// uniforms; the warped `x` is built `Add(Add(Uniform(x0), Var(lane)),
/// Var(col))` — `(x0 + lane)` is the same in every column and leaves the
/// column loop — and `y` is `Add(Uniform(y0), Var(row))`. Building the warp this way and
/// substituting it for `Var(0)`/`Var(1)` is exactly `Kernel::at`.
///
/// # Panics
///
/// - A caller binds each retained name to a batch. Flat rows and callee
///   bodies require closed expressions. A derivative must be lowered before
///   substituting its variable so its chain-rule factor survives.
/// - If fewer than three binder slots are free — neither bound by a
///   reachable `Reduce` nor read by a reachable `Var` in the binder range: a
///   kernel already nesting three folds of its own leaves nothing for the
///   lattice.
fn bind(
    arena: &mut ExprArena,
    root: ExprId,
    Sweep {
        domain,
        lanes,
        order,
        mode,
    }: Sweep,
) -> (ExprId, Traversal) {
    let taken = reachable_taken_binders(arena, root, mode);
    let mut free = (0..Binder::COUNT as u8).filter(|&slot| !taken[slot as usize]);
    let mut next_binder = |which: &str| {
        let slot = free.next().unwrap_or_else(|| {
            panic!(
                "collapse: no free binder slot for the {which} fold — a \
                 kernel already nesting three folds of its own leaves \
                 nothing for the lattice"
            )
        });
        Binder::from_slot(slot).expect("free() only ever yields a slot below Binder::COUNT")
    };
    let row = next_binder("row");
    let col = next_binder("col");
    let lane = next_binder("lane");

    let i = arena.push_var(col.var());
    let l = arena.push_var(lane.var());
    let j = arena.push_var(row.var());

    let x = arena.push_binary(OpKind::Add, l, i);
    let y = j;

    let body = match mode {
        Coordinates::Flat => arena.substitute_vars_with(root, &[(0, x), (1, y)]),
        Coordinates::Callee => {
            assert_eq!(domain.shape.extent(), [lanes, 1]);
            // Lower maps the lane and row binders to the two incoming
            // vectors. Preserve the exact caller rounding and lane variance.
            let body = if arena.at(root).names_a_kernel() {
                let zero = arena.push_const(0.);
                let source = arena.clone();
                let mut calls = Vec::new();
                for n in source.at(root).descendants() {
                    if let ExprData::Ref(k) = n.get() {
                        let [u, v] = k.variance().project_coordinates([l, j], zero);
                        calls.push((source.id_of(n), arena.push_apply(k.clone(), u, v)));
                    }
                }
                if calls.is_empty() {
                    root
                } else {
                    arena.splice_replacing(&source, root, &calls)
                }
            } else {
                root
            };
            arena.substitute_vars_with(body, &[(0, l), (1, j)])
        }
        Coordinates::Caller => {
            // Each definition includes its original warp. Only supply
            // operands the definition reads to avoid false loop dependencies.
            let zero = arena.push_const(0.);
            let source = arena.clone();
            let mut calls = Vec::new();
            for n in source.at(root).descendants() {
                if let ExprData::Ref(k) = n.get() {
                    let [u, v] = k.variance().project_coordinates([x, y], zero);
                    calls.push((source.id_of(n), arena.push_apply(k.clone(), u, v)));
                }
            }
            let body = arena.splice_replacing(&source, root, &calls);
            arena.substitute_vars_with(body, &[(0, x), (1, y)])
        }
    };
    let traversal = Traversal {
        order,
        coordinates: mode,
        row,
        col,
        lane,
        extent: domain.shape.extent(),
        lanes,
    };
    (body, traversal)
}

/// The full pass order, named once so every panic message in this file spells
/// it identically.
const PASS_ORDER: &str = "expand_refs -> lower_dwrt -> collapse -> expand_gather \
     -> expand_transcendentals -> guard";

/// Mark the slots [`bind`] must leave to reachable `Reduce` binders and
/// `Var` reads. This walk also checks the [`PASS_ORDER`] preconditions
/// documented on [`bind`]. Only caller coordinates may retain references.
fn reachable_taken_binders(
    arena: &ExprArena,
    root: ExprId,
    mode: Coordinates,
) -> [bool; Binder::COUNT] {
    let mut taken = [false; Binder::COUNT];
    let mut seen = arena.dag().side_table(false);
    let mut stack = vec![arena.at(root)];
    while let Some(n) = stack.pop() {
        if core::mem::replace(&mut seen[n], true) {
            continue;
        }
        let kids = n.kids();
        match (n.get(), &*kids) {
            (ExprData::Ref(key), _)
                if !matches!(mode, Coordinates::Caller | Coordinates::Callee) =>
            {
                panic!(
                    "collapse: {key:?} is a Ref reachable from root — a name, \
                 and substitute_vars_with copies it through without \
                 reaching the referent's Var(0), so the coordinate warp \
                 would silently never reach it; run expand_refs first \
                 ({PASS_ORDER})"
                )
            }
            (ExprData::Op(OpKind::Dwrt), &[_, _] | [] | [_, _, _, _, ..]) => panic!(
                "collapse: a Dwrt is reachable from root — it must be taken \
                 with respect to Var(0) before this pass substitutes that \
                 variable away; run lower_dwrt first ({PASS_ORDER})"
            ),
            (ExprData::Var(i), _) => {
                if let Some(b) = Binder::from_var(*i) {
                    taken[b.slot() as usize] = true;
                }
            }
            (ExprData::Fold(header), _) => {
                taken[header.fold().binder().slot() as usize] = true;
                taken[header.fold().acc().slot() as usize] = true;
            }
            _ => {}
        }
        stack.extend(n.children());
    }
    taken
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::Kernel;
    use crate::ir::arena::{BufferDecl, BufferIdentity};

    fn domain(extent: [u32; 2]) -> Domain {
        Domain {
            shape: LatticeShape::new(extent),
        }
    }

    /// A traversal of `extent` at `lanes`, for the tests of its pieces.
    fn traversal(extent: [u32; 2], lanes: u32) -> Traversal {
        let slot = |n| Binder::from_slot(n).expect("the slot exists");
        Traversal {
            order: SweepOrder::Rows,
            coordinates: Coordinates::Flat,
            row: slot(0),
            col: slot(1),
            lane: slot(2),
            extent,
            lanes,
        }
    }

    /// Whether `Var(target)` is reachable from `root` — the check
    /// `variance.rs`'s `six_nested_binders_each_take_a_slot` uses to confirm
    /// no rename captured an index it should not have.
    fn reachable_var(arena: &ExprArena, root: ExprId, target: u8) -> bool {
        let mut seen = arena.dag().side_table(false);
        let mut stack = vec![arena.at(root)];
        while let Some(n) = stack.pop() {
            if core::mem::replace(&mut seen[n], true) {
                continue;
            }
            if matches!(*n, ExprData::Var(i) if i == target) {
                return true;
            }
            stack.extend(n.children());
        }
        false
    }

    /// `collapse` builds no loop: the kernel comes back as a value over the
    /// traversal's binders, with no coordinate `Var` left, and the traversal
    /// carries the extent and lanes it was asked for.
    #[test]
    fn collapse_spells_the_coordinates_through_the_binders() {
        let k = Kernel::x().add(&Kernel::y());
        let mut arena = ExprArena::new();
        let root = arena.splice_term(k.term());
        let (body, t) = collapse(&mut arena, root, domain([8, 3]), 4, SweepOrder::Rows);

        assert!(!matches!(*arena.at(body), ExprData::Fold(_)));
        assert!(!reachable_var(&arena, body, 0), "X is substituted away");
        assert!(!reachable_var(&arena, body, 1), "Y is substituted away");
        assert_eq!((t.extent, t.lanes), ([8, 3], 4));

        let v = crate::ir::variance::table(arena.dag())[arena.at(body)];
        assert_eq!(
            v,
            t.variance(),
            "the value depends on all three binders, via x and y, and nothing else"
        );
    }

    #[test]
    fn collapse_takes_the_slots_the_kernel_leaves_free() {
        let k = Kernel::sum_over(4, |i| Kernel::x().add(i));
        let mut arena = ExprArena::new();
        let root = arena.splice_term(k.term());

        let ExprData::Fold(header) = *arena.at(root) else {
            panic!("sum_over must build a Reduce root");
        };
        assert_eq!(
            header.fold().binder().slot(),
            0,
            "test setup: the kernel's own fold binds slot 0"
        );

        let (body, t) = collapse(&mut arena, root, domain([2, 2]), 4, SweepOrder::Rows);
        assert_eq!(
            [t.row.slot(), t.col.slot(), t.lane.slot()],
            [2, 3, 4],
            "slots 0..=1 (index + acc) are taken, so the lattice takes 2, 3, 4 in ascending order"
        );
        assert!(
            reachable_var(&arena, body, Binder::from_slot(0).expect("slot 0").var()),
            "the kernel's own fold must still read its own binder after collapse"
        );
    }

    /// A lane-uniform read stays lane-uniform through collapse: `Gather(buf,
    /// 0.5, Y)`'s row-only address carries only the row bit; `Gather(buf, X,
    /// Y)` carries all three. This is the bit lowering reads to choose a
    /// broadcast load over a gather.
    #[test]
    fn a_row_only_read_stays_lane_uniform_through_collapse() {
        let mut arena = ExprArena::new();
        let buf_id = arena.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 8,
            height: 8,
        });

        let buf1 = arena.push_buffer(buf_id);
        let half = arena.push_const(0.5);
        let y1 = arena.push_var(1);
        let row_only = arena.push_ternary(OpKind::Gather, buf1, half, y1);

        let buf2 = arena.push_buffer(buf_id);
        let x2 = arena.push_var(0);
        let y2 = arena.push_var(1);
        let all_three_read = arena.push_ternary(OpKind::Gather, buf2, x2, y2);

        let root = arena.push_binary(OpKind::Add, row_only, all_three_read);
        let (body, t) = collapse(&mut arena, root, domain([4, 4]), 4, SweepOrder::Rows);

        let v = crate::ir::variance::table(arena.dag());
        let body = arena.at(body);
        let (ExprData::Op(OpKind::Add), &[row_read, full_read]) = (body.get(), &*body.kids())
        else {
            panic!("the sum survives collapse");
        };
        assert_eq!(v[row_read], Variance::from_var(t.row.var()));
        assert_eq!(v[full_read], t.variance());
    }

    /// An exact multiple of the lanes is all full batches: no remainder.
    #[test]
    fn an_exact_multiple_has_no_remainder() {
        let t = traversal([8, 2], 4);
        let pieces = t.pieces();
        assert_eq!(pieces.len(), 1);
        assert_eq!(pieces[0].range, [0, 8]);
        assert_eq!(pieces[0].lanes, 4);
        assert_eq!(
            pieces[0].col,
            Looping::Sweep {
                binder: t.col,
                stride: 4
            }
        );
    }

    /// The remainder comes after the batches, one trip of `r` lanes at `w − r`.
    #[test]
    fn the_remainder_follows_the_batches() {
        let pieces = traversal([10, 1], 4).pieces();
        assert_eq!(pieces.len(), 2);
        assert_eq!((pieces[0].range, pieces[0].lanes), ([0, 8], 4));
        assert_eq!((pieces[1].range, pieces[1].lanes), ([8, 9], 2));
    }

    /// A row narrower than a batch is all remainder.
    #[test]
    fn a_row_narrower_than_a_batch_is_all_remainder() {
        let pieces = traversal([3, 1], 4).pieces();
        assert_eq!(pieces.len(), 1);
        assert_eq!((pieces[0].range, pieces[0].lanes), ([0, 1], 3));
    }

    #[test]
    #[should_panic(expected = "is a Ref reachable from root")]
    fn collapse_refuses_a_ref() {
        let referent = crate::ir::KernelStore::intern(&Kernel::x());

        let mut arena = ExprArena::new();
        let r = arena.push_ref(referent);
        let root = arena.push_binary(OpKind::Add, r, r);
        let _ = collapse(&mut arena, root, domain([2, 2]), 4, SweepOrder::Rows);
    }

    /// A `Dwrt` reaching `collapse` has not been taken with respect to
    /// `Var(0)` yet — refused rather than substituted with the wrong
    /// chain-rule factor.
    #[test]
    #[should_panic(expected = "a Dwrt is reachable from root")]
    fn collapse_refuses_a_dwrt() {
        let mut arena = ExprArena::new();
        let x = arena.push_var(0);
        let wrt = arena.push_const(0.0);
        let root = arena.push_binary(OpKind::Dwrt, x, wrt);
        let _ = collapse(&mut arena, root, domain([2, 2]), 4, SweepOrder::Rows);
    }

    #[test]
    fn floor_recip_contramap_is_exact_across_f32_index_domain() {
        let eval = |i: u32, w: u32| -> (u32, u32) {
            let fi = i as f32;
            let fw = w as f32;
            let inv_w = floor_recip_f32(w);
            let q0 = (fi * inv_w).floor();
            let r0 = fi - q0 * fw;
            let (x, y) = if r0 < fw {
                (r0, q0)
            } else {
                (r0 - fw, q0 + 1.0)
            };
            (x as u32, y as u32)
        };
        const MAX_I: u32 = crate::lattice::EXACT_F32_INDEX as u32;
        for w in [3u32, 5, 6, 7, 9, 11, 13, 17, 31, 37, 49, 63, 127, 255] {
            for i in 0..10_000 {
                assert_eq!(eval(i, w), (i % w, i / w), "w={w}, i={i}");
            }
            for i in (MAX_I - 10_000)..MAX_I {
                assert_eq!(eval(i, w), (i % w, i / w), "w={w}, i={i}");
            }
        }
    }

    #[test]
    fn dense_plan_selects_linearization_and_padding_without_hurting_wide_rows() {
        for lanes in [4u32, 8, 16] {
            // Multiple of lane width: 2D already has 0 tails and keeps Y-LICM.
            assert_eq!(
                dense_plan_for_lanes([1920, 1080], lanes, TailPadding::Exact),
                DensePlan::Rows2D
            );
            assert_eq!(
                dense_plan_for_lanes([1920, 1080], lanes, TailPadding::Pad),
                DensePlan::Rows2D
            );
            // Wide non-multiple: preserve per-row Y-LICM.
            assert_eq!(
                dense_plan_for_lanes([977, 540], lanes, TailPadding::Exact),
                DensePlan::Rows2D
            );
            assert_eq!(
                dense_plan_for_lanes([977, 540], lanes, TailPadding::Pad),
                DensePlan::Rows2D
            );
            // Narrow W < L: always linearize.
            assert_eq!(
                dense_plan_for_lanes([3, 100], lanes, TailPadding::Exact),
                DensePlan::Linearize(Linearize { width: 3, len: 300 })
            );
            assert_eq!(
                dense_plan_for_lanes([3, 100], lanes, TailPadding::Pad),
                DensePlan::Linearize(Linearize {
                    width: 3,
                    len: 300u32.next_multiple_of(lanes),
                })
            );
            // Medium non-multiple 37x11: linearize with <=1 tail (exact) or 0 tails (padded).
            assert_eq!(
                dense_plan_for_lanes([37, 11], lanes, TailPadding::Exact),
                DensePlan::Linearize(Linearize {
                    width: 37,
                    len: 407
                })
            );
            assert_eq!(
                dense_plan_for_lanes([37, 11], lanes, TailPadding::Pad),
                DensePlan::Linearize(Linearize {
                    width: 37,
                    len: 407u32.next_multiple_of(lanes),
                })
            );
            // 1D non-multiple: no contramap needed; pad only when caller owns buffer.
            assert_eq!(
                dense_plan_for_lanes([37, 1], lanes, TailPadding::Exact),
                DensePlan::Rows2D
            );
            assert_eq!(
                dense_plan_for_lanes([37, 1], lanes, TailPadding::Pad),
                DensePlan::Pad1D(37u32.next_multiple_of(lanes))
            );
            // Exceeds EXACT_F32_INDEX: never lose f32 index precision.
            assert_eq!(
                dense_plan_for_lanes([3, 10_000_000], lanes, TailPadding::Exact),
                DensePlan::Rows2D
            );
            assert_eq!(
                dense_plan_for_lanes([3, 10_000_000], lanes, TailPadding::Pad),
                DensePlan::Rows2D
            );
        }
    }

    #[test]
    fn linearized_traversal_has_at_most_one_tail_and_zero_when_padded() {
        for lanes in [4u32, 8, 16] {
            let DensePlan::Linearize(exact) =
                dense_plan_for_lanes([37, 11], lanes, TailPadding::Exact)
            else {
                panic!("expected exact linearization for 37x11");
            };
            let exact_pieces = traversal([exact.len, 1], lanes).pieces();
            let exact_tails = exact_pieces.iter().filter(|p| p.lanes < lanes).count();
            assert!(
                exact_tails <= 1,
                "expected <= 1 tail piece, got {exact_tails}"
            );

            let DensePlan::Linearize(padded) =
                dense_plan_for_lanes([37, 11], lanes, TailPadding::Pad)
            else {
                panic!("expected padded linearization for 37x11");
            };
            let padded_pieces = traversal([padded.len, 1], lanes).pieces();
            let padded_tails = padded_pieces.iter().filter(|p| p.lanes < lanes).count();
            assert_eq!(
                padded_tails, 0,
                "padded linearized traversal must have 0 tails"
            );
        }
    }
}
