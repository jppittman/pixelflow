//! Schedule-parametric vector costs: $\text{cost}(e, S) = \langle \vec{c}(e), \vec{t}(S) \rangle$.
//!
//! Instead of baking a single lattice shape into a scalar cost at extraction
//! time, each candidate carries a 4-component [`CostVector`] over the variance
//! scopes `[Call, Row, Col, Pixel]` (`∅`, `{Y}`, `{X}`, `{X, Y}`), and
//! schedule selection at JIT time is a single inner product
//! $\langle \vec{c}, \vec{t}(S) \rangle$ against the schedule's [`TripVector`].

#[cfg(test)]
use pixelflow_ir::Kernel;
#[cfg(test)]
use pixelflow_ir::arena::{BufferDecl, BufferIdentity};
use pixelflow_ir::arena::{ExprArena, ExprId};
#[cfg(test)]
use pixelflow_ir::contraction::{Contraction, Real};
use pixelflow_ir::{ExprData, LatticeShape, OpKind, Variance};

/// The four variance scopes of a 2D lattice factorization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Scope {
    /// Invariant in both `X` and `Y` (runs once per call).
    Call = 0,
    /// Varies only in `Y` (runs once per row).
    Row = 1,
    /// Varies only in `X` (runs once per column batch when stripped/col-major).
    Col = 2,
    /// Varies in both `X` and `Y` (runs once per batch per row).
    Pixel = 3,
}

/// Shape-independent work vector `[Call, Row, Col, Pixel]` for one candidate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CostVector(pub [u64; 4]);

impl CostVector {
    /// Zero work in every scope.
    #[cfg(test)]
    pub const ZERO: Self = Self([0; 4]);

    /// Bucket every live op in `(arena, root)` into `[Call, Row, Col, Pixel]`
    /// by its variance in `X` (`Var(0)`) and `Y` (`Var(1)`).
    #[must_use]
    pub fn of_arena(arena: &ExprArena, root: ExprId, op_cost: impl Fn(OpKind) -> u64) -> Self {
        let dag = arena.dag();
        let variance = pixelflow_ir::variance::table(dag);
        let mut live = dag.side_table(false);
        live[arena.at(root)] = true;
        for n in dag.iter().rev() {
            if !live[n] {
                continue;
            }
            for c in n.children() {
                live[c] = true;
            }
        }
        let mut buckets = [0u64; 4];
        for n in dag.iter() {
            if !live[n] {
                continue;
            }
            let ExprData::Op(op) = *n.get() else {
                continue;
            };
            let v = variance[n];
            let has_x = !v.intersection(Variance::X).is_const();
            let has_y = !v.intersection(Variance::Y).is_const();
            let scope = match (has_x, has_y) {
                (false, false) => Scope::Call,
                (false, true) => Scope::Row,
                (true, false) => Scope::Col,
                (true, true) => Scope::Pixel,
            };
            buckets[scope as usize] = buckets[scope as usize].saturating_add(op_cost(op));
        }
        Self(buckets)
    }

    /// Evaluate the total cost under schedule `trips`: $\langle \vec{c}, \vec{t} \rangle$.
    #[must_use]
    pub fn price(self, trips: TripVector) -> u128 {
        let mut total = 0u128;
        for i in 0..4 {
            total += u128::from(self.0[i]) * u128::from(trips.0[i]);
        }
        total
    }
}

/// Dual trip-count vector `[Call, Row, Col, Pixel]` determined by a schedule
/// and runtime extent `(W, H, L)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TripVector(pub [u64; 4]);

impl TripVector {
    /// Standard row-major collapse without an `X`-strip table: `Row`-only work
    /// hoists to `H`, while `Col`-only and `Pixel` work both run `H * batches`.
    #[must_use]
    pub fn row_major(shape: LatticeShape, lanes: u32) -> Self {
        let [w, h] = shape.extent();
        let batches = u64::from(w.div_ceil(lanes.max(1)));
        let rows = u64::from(h);
        let pixels = rows * batches;
        Self([1, rows, pixels, pixels])
    }

    /// Row-major collapse with a 1D `X`-strip cache: `Col`-only work runs once
    /// per column batch (`batches`), `Row`-only runs `H`, `Pixel` runs `H * batches`.
    #[cfg(test)]
    #[must_use]
    pub fn row_major_with_x_strip(shape: LatticeShape, lanes: u32) -> Self {
        let [w, h] = shape.extent();
        let batches = u64::from(w.div_ceil(lanes.max(1)));
        let rows = u64::from(h);
        Self([1, rows, batches, rows * batches])
    }

    /// Column-major collapse: `Col`-only work hoists to the outer loop (`batches`),
    /// while `Row`-only and `Pixel` work run `H * batches`.
    #[cfg(test)]
    #[must_use]
    pub fn col_major(shape: LatticeShape, lanes: u32) -> Self {
        let [w, h] = shape.extent();
        let batches = u64::from(w.div_ceil(lanes.max(1)));
        let rows = u64::from(h);
        let pixels = rows * batches;
        Self([1, pixels, batches, pixels])
    }
}

/// Table of candidate [`CostVector`]s for JIT-time schedule selection via
/// $\arg\min_i \langle \vec{c}_i, \vec{t}(S) \rangle$.
#[derive(Clone, Debug, Default)]
pub struct CostMatrix<T> {
    entries: Vec<(T, CostVector)>,
}

impl<T> CostMatrix<T> {
    /// Create an empty cost matrix.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Append a candidate and its [`CostVector`].
    pub fn push(&mut self, candidate: T, cost: CostVector) {
        self.entries.push((candidate, cost));
    }

    /// All candidate entries.
    #[cfg(test)]
    #[must_use]
    pub fn entries(&self) -> &[(T, CostVector)] {
        &self.entries
    }

    /// Select the cheapest candidate for `trips` via $\arg\min_i \langle \vec{c}_i, \vec{t} \rangle$.
    #[must_use]
    pub fn select(&self, trips: TripVector) -> Option<(&T, u128)> {
        self.entries
            .iter()
            .map(|(item, cost)| (item, cost.price(trips)))
            .min_by_key(|&(_, score)| score)
    }

    /// Build a self-hosted PixelFlow [`Contraction<Real>`] matmul (`M × 4 × N`)
    /// that scores every candidate in `self` against every schedule in
    /// `schedules` via `C · T`, with both buffers already bound.
    ///
    /// # Panics
    /// Panics if `self` or `schedules` is empty.
    #[cfg(test)]
    #[must_use]
    pub fn matmul(&self, schedules: &[TripVector]) -> Contraction<Real> {
        let m = u32::try_from(self.entries.len()).expect("candidate count overflow");
        let n = u32::try_from(schedules.len()).expect("schedule count overflow");
        assert!(
            m > 0 && n > 0,
            "CostMatrix::matmul requires non-empty inputs"
        );

        let costs_buffer = BufferDecl {
            id: BufferIdentity::mint(),
            width: 4,
            height: m,
        };
        let trips_buffer = BufferDecl {
            id: BufferIdentity::mint(),
            width: n,
            height: 4,
        };
        let costs_data: Vec<f32> = self
            .entries
            .iter()
            .flat_map(|(_, c)| c.0.map(|v| v as f32))
            .collect();
        let mut trips_data = vec![0.0f32; 4 * schedules.len()];
        for (col, t) in schedules.iter().enumerate() {
            for row in 0..4 {
                trips_data[row * schedules.len() + col] = t.0[row] as f32;
            }
        }
        let read_f32 = |buffer: BufferDecl, x: &Kernel, y: &Kernel| -> Kernel {
            let mut arena = ExprArena::new();
            let id = arena.declare_buffer(buffer);
            let x = arena.splice_term(x.term());
            let y = arena.splice_term(y.term());
            let root = arena.push_gather(id, x, y);
            Kernel::from_parts(arena, root)
        };
        Contraction::<Real>::matmul(
            [m, 4, n],
            |row, k| read_f32(costs_buffer, k, row),
            |k, col| read_f32(trips_buffer, col, k),
        )
        .with_buffer_data(costs_buffer.id, std::sync::Arc::from(costs_data))
        .with_buffer_data(trips_buffer.id, std::sync::Arc::from(trips_data))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op_cost(op: OpKind) -> u64 {
        match op {
            OpKind::Exp => 20,
            OpKind::Add => 4,
            OpKind::Mul => 5,
            _ => 1,
        }
    }

    #[test]
    fn exp_x_plus_y_vs_exp_x_times_exp_y_flips_by_schedule_trip_vector() {
        // Candidate A: exp(X + Y) -> all work in Pixel scope: [0, 0, 0, 24]
        let mut a = ExprArena::new();
        let (x, y) = (a.push_var(0), a.push_var(1));
        let sum = a.push_binary(OpKind::Add, x, y);
        let root_a = a.push_unary(OpKind::Exp, sum);
        let cost_a = CostVector::of_arena(&a, root_a, op_cost);
        assert_eq!(cost_a, CostVector([0, 0, 0, 24]));

        // Candidate B: exp(X) * exp(Y) -> [0, 20, 20, 5]
        let mut b = ExprArena::new();
        let (x, y) = (b.push_var(0), b.push_var(1));
        let ex = b.push_unary(OpKind::Exp, x);
        let ey = b.push_unary(OpKind::Exp, y);
        let root_b = b.push_binary(OpKind::Mul, ex, ey);
        let cost_b = CostVector::of_arena(&b, root_b, op_cost);
        assert_eq!(cost_b, CostVector([0, 20, 20, 5]));

        let mut matrix = CostMatrix::new();
        matrix.push("exp(X+Y)", cost_a);
        matrix.push("exp(X)*exp(Y)", cost_b);
        assert_eq!(matrix.entries().len(), 2);

        // At 1x1: exp(X+Y) wins (24 vs 45).
        let (winner_1x1, _) = matrix
            .select(TripVector::row_major_with_x_strip(
                LatticeShape::new([1, 1]),
                4,
            ))
            .unwrap();
        assert_eq!(*winner_1x1, "exp(X+Y)");

        // At 64x64 row-major WITHOUT X-strip: exp(X+Y) wins (24*1024 vs 25*1024 + 20*64).
        let (winner_no_strip, _) = matrix
            .select(TripVector::row_major(LatticeShape::new([64, 64]), 4))
            .unwrap();
        assert_eq!(*winner_no_strip, "exp(X+Y)");

        // At 64x64 row-major WITH X-strip: exp(X)*exp(Y) wins (6,720 vs 24,576)!
        let s_strip = TripVector::row_major_with_x_strip(LatticeShape::new([64, 64]), 4);
        let (winner_strip, score_strip) = matrix.select(s_strip).unwrap();
        assert_eq!(*winner_strip, "exp(X)*exp(Y)");
        assert_eq!(score_strip, 20 * 64 + 20 * 16 + 5 * 1024);

        // Col-major trip vector and zero cost vector.
        let s_col = TripVector::col_major(LatticeShape::new([64, 64]), 4);
        assert_eq!(s_col, TripVector([1, 1024, 16, 1024]));
        assert_eq!(CostVector::ZERO.price(s_col), 0);

        // Self-hosted matmul contraction builds cleanly with bound cost & trip buffers.
        let mm = matrix.matmul(&[s_strip, s_col]);
        let kernel = mm.canonical();
        assert!(!kernel.dag().is_empty());
    }
}
