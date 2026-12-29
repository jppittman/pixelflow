//! Operation counts of an immutable, linked expression. A cell records
//! multiplicity before any choice of traversal or hardware. The DAG owns
//! identity. A matrix describes one fixed choice of sharing.
use crate::{
    Bound, ExprArena, ExprData, FoldHeader, Kernel, KnownRange, Lit, Node, OpKind, SideTable,
    Variance, arena::UniformIdentity, fold::BoundEnd, kind::OpMap, variance,
};
use alloc::{boxed::Box, collections::BTreeMap, vec::Vec};
use core::borrow::Borrow;

/// Dependency rows in export order.
pub const ROWS: [Variance; 4] = [Variance::CONST, Variance::X, Variance::Y, Variance::COORDS];

/// One total per dependency in [ROWS] order, after contracting operation columns.
pub type RowTotals = [u128; ROWS.len()];

fn row(axes: Variance) -> usize {
    match axes {
        Variance::CONST => 0,
        Variance::X => 1,
        Variance::Y => 2,
        Variance::COORDS => 3,
        _ => panic!("a spatial operation row requires closed coordinates"),
    }
}

/// Arithmetic per visit, after assigning trip counts to any reductions.
/// Read a cell as matrix.row(axes)[op]. Leaves are counted too, even when
/// a particular hardware model will assign them zero cost.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct OperationMatrix {
    rows: [OpMap<u128>; ROWS.len()],
}

impl OperationMatrix {
    /// An entire dependency row indexed by operation.
    ///
    /// # Panics
    /// The row must be a subset of the spatial axes.
    #[must_use]
    pub fn row(&self, axes: Variance) -> &OpMap<u128> {
        &self.rows[row(axes)]
    }

    /// Add a scheduled instruction to its dependency row.
    ///
    /// # Errors
    /// Reports overflow before changing the matrix.
    ///
    /// # Panics
    /// Axes must be spatial.
    pub fn record(&mut self, axes: Variance, op: OpKind, count: u128) -> Result<(), MatrixError> {
        self.add(row(axes), op, count)
    }

    fn add(&mut self, i: usize, op: OpKind, n: u128) -> Result<(), MatrixError> {
        let cell = &mut self.rows[i][op];
        *cell = cell.checked_add(n).ok_or(MatrixError::Overflow)?;
        Ok(())
    }

    /// Multiply this matrix by a nonnegative operation weight vector.
    ///
    /// # Errors
    /// A weighted row must fit in u128.
    pub fn contract(&self, weights: &OpMap<usize>) -> Result<RowTotals, MatrixError> {
        let mut rows = RowTotals::default();
        for (row, counts) in rows.iter_mut().zip(&self.rows) {
            for (op, &count) in counts.iter() {
                add_product(row, count, weights[op] as u128)?;
            }
        }
        Ok(rows)
    }

    /// Move counts through an argument map without opening the expression.
    /// This preserves operation identities. It excludes argument evaluation
    /// and any *new* equalities induced by substitution. For exact counts
    /// after aliasing, measure the composed kernel once.
    ///
    /// # Panics
    /// Caller coordinates must be spatial and counts must fit u128.
    #[must_use]
    pub fn pullback(&self, arguments: [Variance; 2]) -> Self {
        let mut out = Self::default();
        for (i, axes) in ROWS.into_iter().enumerate() {
            let target = row(axes.pullback(arguments));
            for (op, &n) in self.rows[i].iter() {
                out.add(target, op, n)
                    .expect("operation count exceeds u128");
            }
        }
        out
    }
}

// A sparse observation remains cheap to retain for small named definitions.
struct Entry {
    op: OpKind,
    count: u32,
}
fn sparse(counts: &OpMap<u32>) -> Box<[Entry]> {
    counts
        .iter()
        .filter_map(|(op, &count)| (count != 0).then_some(Entry { op, count }))
        .collect()
}

struct Reduction {
    // A computed end still admits an explicit estimate, but cannot be bound
    // as an independent trip count. Retain the reason for refusing it.
    bounds: Result<(Bound<UniformIdentity>, Bound<UniformIdentity>), BoundEnd>,
    header: FoldHeader,
    axes: Variance,
    body: [Box<[Entry]>; ROWS.len()],
    children: Box<[usize]>,
}

/// The retained part of an expression's cost. Immutable folds carry their
/// operation counts and scope nesting, so even a different trip estimate
/// needs no expression traversal. There are no input buffers or target prices.
pub struct OperationSummary {
    result: Variance,
    base: [Box<[Entry]>; ROWS.len()],
    reductions: Box<[Reduction]>,
}

impl OperationSummary {
    pub(crate) fn of(kernel: &Kernel) -> Self {
        // Splicing interns concatenated layouts. Linking also resolves any
        // coincident operations introduced by actual argument substitution.
        let mut arena = ExprArena::new();
        let root = arena.splice_term(kernel.term());
        let (arena, root) = if arena.at(root).names_a_kernel() {
            let root = crate::passes::expand_refs(&mut arena, root);
            arena.compact(root)
        } else {
            (arena, root)
        };
        Self::from_linked(&arena, root)
    }

    /// Summarize an extracted implementation in its own arena. Ignore
    /// alternatives that did not survive, including unreachable folds.
    /// No arena clone, new kernel, linking or saturation is needed.
    ///
    /// # Panics
    /// The reachable expression must be linked and closed over all indices.
    #[must_use]
    pub fn from_linked(arena: &ExprArena, root: crate::ExprId) -> Self {
        assert!(
            !arena.at(root).names_a_kernel(),
            "unlinked operation summary"
        );
        assert!(
            arena.at(root).free_index().is_none(),
            "unbound operation summary"
        );
        let scopes = variance::table(arena.dag());
        let mut counts = [OpMap::<u32>::splat(0); ROWS.len()];
        let mut live_folds = None;
        for n in arena.at(root).descendants() {
            if let ExprData::Reduce(_) = n.get() {
                live_folds.get_or_insert_with(|| arena.dag().side_table(false))[n] = true;
                continue;
            }
            if !scopes[n].depends_on_binder() {
                let slot = &mut counts[row(scopes[n])][n.kind()];
                *slot = slot
                    .checked_add(1)
                    .expect("more operations than arena indices");
            }
        }
        let reductions = if let Some(live) = live_folds {
            reductions(arena, &scopes, |n| live[n], |_| {})
        } else {
            Vec::new()
        };
        Self {
            result: scopes[arena.at(root)],
            base: counts.map(|ops| sparse(&ops)),
            reductions: reductions.into_boxed_slice(),
        }
    }

    /// Whether the linked expression contains a reduction, including in a callee.
    #[must_use]
    pub fn has_reductions(&self) -> bool {
        !self.reductions.is_empty()
    }

    /// Price the existing inline schedule. Each reduction is evaluated in
    /// its output scope, including all the operations owned by its binders.
    ///
    /// # Panics
    /// Counts beyond u128 are rejected.
    pub fn matrix(&self, trips: impl FnMut(FoldHeader) -> u64) -> OperationMatrix {
        self.matrix_for(FoldSchedule::Inline, trips)
    }

    /// Keep index multiplicity separate from the spatial support of each
    /// operation. Changing this projection does not repeat graph analysis.
    /// Projecting gives a candidate work estimate only. The caller must
    /// establish legal index domains and include storage and transfer.
    ///
    /// # Panics
    /// Counts beyond u128 are rejected.
    pub fn matrix_for(
        &self,
        schedule: FoldSchedule,
        mut trips: impl FnMut(FoldHeader) -> u64,
    ) -> OperationMatrix {
        self.try_matrix(schedule, |_, header| Ok(trips(header)))
            .expect("operation count exceeds u128")
    }

    fn fixed(&self) -> OperationMatrix {
        let mut result = OperationMatrix::default();
        for (i, terms) in self.base.iter().enumerate() {
            for entry in terms {
                result.rows[i][entry.op] = u128::from(entry.count);
            }
        }
        result
    }

    fn try_matrix(
        &self,
        schedule: FoldSchedule,
        trips: impl FnMut(usize, FoldHeader) -> Result<u64, MatrixError>,
    ) -> Result<OperationMatrix, MatrixError> {
        FoldWork {
            reductions: &self.reductions,
            trips,
        }
        .aggregate(schedule, self.fixed(), |i, steps, combines| {
            Ok(self.reductions[i].local(FoldSchedule::Projected, steps, combines))
        })
    }

    /// Retain a factored matrix for rebinding rectangular folds. Only trip
    /// counts are symbolic here. The caller supplies spatial frequencies and
    /// operation prices separately, after choosing a legal schedule.
    ///
    /// # Errors
    /// Refuses computed or index-dependent bounds. Neither has an independent
    /// uniform count. An explicit estimate remains possible via [Self::matrix_for].
    pub fn symbolic(&self, schedule: FoldSchedule) -> Result<SymbolicMatrix<'_>, MatrixError> {
        let mut parameters = Vec::new();
        let mut slots = BTreeMap::new();
        let mut slot = |id| {
            *slots.entry(id).or_insert_with(|| {
                parameters.push(id);
                parameters.len() - 1
            })
        };
        let mut bounds = Vec::with_capacity(self.reductions.len());
        for (reduction, r) in self.reductions.iter().enumerate() {
            let (lo, hi) = r
                .bounds
                .map_err(|end| MatrixError::UnsupportedBound { reduction, end })?;
            bounds.push((lo.map(&mut slot), hi.map(&mut slot)));
        }
        Ok(SymbolicMatrix {
            summary: self,
            schedule,
            parameters: parameters.into_boxed_slice(),
            bounds: bounds.into_boxed_slice(),
        })
    }

    /// Total heap storage of this summary, excluding the owner.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.base.iter().map(|r| size_of_val(&**r)).sum::<usize>()
            + size_of_val(&*self.reductions)
            + self
                .reductions
                .iter()
                .map(|r| {
                    r.body.iter().map(|b| size_of_val(&**b)).sum::<usize>()
                        + size_of_val(&*r.children)
                })
                .sum::<usize>()
    }
}

/// A projection of the same indexed work onto spatial execution scopes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FoldSchedule {
    /// Evaluate every operation at the spatial frequency of the enclosing fold.
    Inline,
    /// Reuse each operation at its minimum spatial support per index tuple.
    /// This is an idealized lower work count for rectangular domains.
    Projected,
}

impl FoldSchedule {
    fn row(self, axes: Variance, own: usize) -> usize {
        match self {
            Self::Inline => row(axes),
            Self::Projected => own,
        }
    }
}

/// Why an exact operation matrix is unavailable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MatrixError {
    /// The indicated end is neither literal nor a direct uniform.
    UnsupportedBound {
        /// Child-before-parent ordinal in this summary.
        reduction: usize,
        /// The end of the half-open interval.
        end: BoundEnd,
    },
    /// A required bound had no supplied value.
    Unbound(UniformIdentity),
    /// The value violates the parameter domain or the fold counter domain.
    InvalidCount(UniformIdentity),
    /// An operation multiplicity or weighted total exceeds u128.
    Overflow,
}

/// A piecewise polynomial matrix over the uniform endpoints of rectangular
/// ranges. For a reduction with trip count `n`, its contribution is
/// `n * (body + sum(children)) + max(n - 1, 0) * combine`. The retained
/// reduction DAG keeps products factored, including shared nested folds.
pub struct SymbolicMatrix<'a> {
    summary: &'a OperationSummary,
    schedule: FoldSchedule,
    parameters: Box<[UniformIdentity]>,
    bounds: Box<[(Bound<usize>, Bound<usize>)]>,
}

impl SymbolicMatrix<'_> {
    /// Distinct uniform identities needed to bind this matrix.
    #[must_use]
    pub fn parameters(&self) -> &[UniformIdentity] {
        &self.parameters
    }

    /// Substitute each bound uniform once. No kernel traversal, extraction
    /// or code generation occurs. The returned matrix can be repriced for
    /// different extents and targets without rebinding.
    ///
    /// # Errors
    /// Reports missing or invalid counts and arithmetic overflow. A reversed
    /// dynamic range is empty, as it is in the expression.
    pub fn bind(
        &self,
        value: impl FnMut(UniformIdentity) -> Option<f32>,
    ) -> Result<OperationMatrix, MatrixError> {
        self.summary.try_matrix(self.schedule, self.trips(value)?)
    }

    /// Apply the same column weights to every coefficient once. Trip counts
    /// remain symbolic. Neither the weights nor dense matrices are retained.
    ///
    /// # Errors
    /// A weighted coefficient must fit in u128.
    pub fn contract(&self, weights: &OpMap<usize>) -> Result<SymbolicRows<'_>, MatrixError> {
        let mut terms = Vec::with_capacity(self.summary.reductions.len());
        for r in &self.summary.reductions {
            terms.push((
                r.local(FoldSchedule::Projected, 1, 0).contract(weights)?,
                r.local(FoldSchedule::Projected, 0, 1).contract(weights)?,
            ));
        }
        Ok(SymbolicRows {
            matrix: self,
            fixed: self.summary.fixed().contract(weights)?,
            terms: terms.into_boxed_slice(),
        })
    }

    fn trips(
        &self,
        mut value: impl FnMut(UniformIdentity) -> Option<f32>,
    ) -> Result<impl Fn(usize, FoldHeader) -> Result<u64, MatrixError> + '_, MatrixError> {
        let mut values = Vec::with_capacity(self.parameters.len());
        for &id in &self.parameters {
            let supplied = value(id).ok_or(MatrixError::Unbound(id))?;
            values.push(
                id.admit(supplied)
                    .map_err(|_| MatrixError::InvalidCount(id))?,
            );
        }
        Ok(move |i: usize, header: FoldHeader| {
            let (lo, hi) = self.bounds[i];
            let (lo, hi) = Bound::discover(lo, hi, |i| Some(Lit::Real(values[i])))
                .expect("a real uniform has the sort of a fold bound");
            if let Some(i) = lo.value().or(hi.value()) {
                return Err(MatrixError::InvalidCount(self.parameters[i]));
            }
            let range = KnownRange::of(header.fold(), lo, hi)
                .expect("both fold bounds have resolved to counts");
            Ok(range.len())
        })
    }
}

/// The four symbolic rows of `M w` for a fixed operation weight vector.
/// Rebinding evaluates the factored fold DAG using only scalar coefficients.
pub struct SymbolicRows<'a> {
    matrix: &'a SymbolicMatrix<'a>,
    fixed: RowTotals,
    terms: Box<[(RowTotals, RowTotals)]>,
}

/// Target-priced dependency rows carried by a linked scene. Only fold edges,
/// argument slots and scalar coefficients cross the build boundary.
pub struct LinkedRows {
    summary: OperationSummary,
    schedule: FoldSchedule,
    fixed: RowTotals,
    terms: Box<[(RowTotals, RowTotals)]>,
}

impl LinkedRows {
    /// Restore an original build-local coefficient stream. The caller
    /// supplies slots in the same order used by [SymbolicRows::write].
    ///
    /// # Panics
    /// Rejects invalid fold headers, forward edges and unknown slots.
    pub fn read(mut word: impl FnMut() -> u128, inputs: &[crate::Uniform]) -> Self {
        let fixed = ROWS.map(|_| word());
        let schedule = match word() {
            0 => FoldSchedule::Inline,
            1 => FoldSchedule::Projected,
            _ => panic!("invalid fold scope"),
        };
        let count = usize::try_from(word()).expect("fold count");
        let mut reductions = Vec::with_capacity(count);
        let mut terms = Vec::with_capacity(count);
        for i in 0..count {
            let header = FoldHeader::from_bits(word()).expect("invalid linked fold");
            let axes = match usize::try_from(word()).expect("row index") {
                n if n == ROWS.len() => Variance::BINDERS,
                n => ROWS[n],
            };
            let [lo, hi] = [(); 2].map(|_| {
                let b = word();
                if b & 1 == 0 {
                    Bound::Lit(u64::try_from(b >> 1).expect("bound overflow"))
                } else {
                    Bound::Value(inputs[usize::try_from(b >> 1).expect("slot overflow")].identity())
                }
            });
            let children = (0..word())
                .map(|_| {
                    let child = usize::try_from(word()).expect("child index");
                    assert!(child < i, "invalid fold edge");
                    child
                })
                .collect();
            terms.push((ROWS.map(|_| word()), ROWS.map(|_| word())));
            reductions.push(Reduction {
                bounds: Ok((lo, hi)),
                header,
                axes,
                children,
                body: Default::default(),
            });
        }
        Self {
            summary: OperationSummary {
                result: Variance::CONST,
                base: Default::default(),
                reductions: reductions.into_boxed_slice(),
            },
            schedule,
            fixed,
            terms: terms.into_boxed_slice(),
        }
    }

    /// Bind schedule arguments with the same range and overflow semantics
    /// used during compilation. A closed program needs no fold traversal.
    ///
    /// # Errors
    /// Reports invalid counts, missing inputs and arithmetic overflow.
    pub fn bind(
        &self,
        value: impl FnMut(UniformIdentity) -> Option<f32>,
    ) -> Result<RowTotals, MatrixError> {
        if self.terms.is_empty() {
            return Ok(self.fixed);
        }
        let matrix = self.summary.symbolic(self.schedule)?;
        matrix.weighted(self.fixed, &self.terms, value)
    }
}

impl SymbolicRows<'_> {
    /// Export prices, folding closed trip counts at build time.
    ///
    /// # Errors
    /// Rejects unbound schedule values or overflow.
    pub fn write(
        &self,
        inputs: &[crate::Uniform],
        mut word: impl FnMut(u128),
    ) -> Result<(), MatrixError> {
        let closed = self.matrix.parameters.is_empty();
        let fixed = if closed {
            self.bind(|_| None)?
        } else {
            self.fixed
        };
        for v in fixed {
            word(v);
        }
        word(match self.matrix.schedule {
            FoldSchedule::Inline => 0,
            FoldSchedule::Projected => 1,
        });
        if closed {
            word(0);
            return Ok(());
        }
        word(self.terms.len() as u128);
        for (r, (step, combine)) in self.matrix.summary.reductions.iter().zip(&self.terms) {
            word(r.header.to_bits());
            word(if r.axes.depends_on_binder() {
                ROWS.len()
            } else {
                row(r.axes)
            } as u128);
            let (lo, hi) = r.bounds.expect("validated symbolic bounds");
            for b in [lo, hi] {
                word(match b {
                    Bound::Lit(n) => u128::from(n) << 1,
                    Bound::Value(id) => {
                        let i = inputs
                            .iter()
                            .position(|u| u.identity() == id)
                            .ok_or(MatrixError::Unbound(id))?;
                        ((i as u128) << 1) | 1
                    }
                });
            }
            word(r.children.len() as u128);
            for &c in &r.children {
                word(c as u128);
            }
            for &v in step.iter().chain(combine) {
                word(v);
            }
        }
        Ok(())
    }

    /// Read each distinct uniform endpoint once and evaluate the weighted
    /// rows. A caller can apply any number of frequency vectors afterwards.
    ///
    /// # Errors
    /// Reports missing or invalid counts and overflow in weighted work.
    pub fn bind(
        &self,
        value: impl FnMut(UniformIdentity) -> Option<f32>,
    ) -> Result<RowTotals, MatrixError> {
        self.matrix.weighted(self.fixed, &self.terms, value)
    }
}

impl SymbolicMatrix<'_> {
    fn weighted(
        &self,
        fixed: RowTotals,
        terms: &[(RowTotals, RowTotals)],
        value: impl FnMut(UniformIdentity) -> Option<f32>,
    ) -> Result<RowTotals, MatrixError> {
        FoldWork {
            reductions: &self.summary.reductions,
            trips: self.trips(value)?,
        }
        .aggregate(self.schedule, fixed, |i, steps, combines| {
            let (step, combine) = &terms[i];
            let mut result = RowTotals::default();
            result.accumulate(step, u128::from(steps), core::convert::identity)?;
            result.accumulate(combine, u128::from(combines), core::convert::identity)?;
            Ok(result)
        })
    }
}

fn add_product(total: &mut u128, a: u128, b: u128) -> Result<(), MatrixError> {
    let product = a.checked_mul(b).ok_or(MatrixError::Overflow)?;
    *total = total.checked_add(product).ok_or(MatrixError::Overflow)?;
    Ok(())
}

// Projection and trip multiplication commute with column contraction.
// Only the representation of a partial sum differs between the two.
trait Totals: Default {
    // Nested matrices are large. Four scalar rows fit directly in the table.
    type Stored: From<Self> + Borrow<Self>;

    fn accumulate(
        &mut self,
        other: &Self,
        times: u128,
        target: impl Fn(usize) -> usize,
    ) -> Result<(), MatrixError>;
}

impl Totals for RowTotals {
    type Stored = Self;

    fn accumulate(
        &mut self,
        other: &Self,
        times: u128,
        target: impl Fn(usize) -> usize,
    ) -> Result<(), MatrixError> {
        for (i, &units) in other.iter().enumerate() {
            add_product(&mut self[target(i)], units, times)?;
        }
        Ok(())
    }
}

impl Totals for OperationMatrix {
    type Stored = Box<Self>;

    fn accumulate(
        &mut self,
        other: &Self,
        times: u128,
        target: impl Fn(usize) -> usize,
    ) -> Result<(), MatrixError> {
        for (i, ops) in other.rows.iter().enumerate() {
            for (op, &count) in ops.iter() {
                if count != 0 {
                    add_product(&mut self.rows[target(i)][op], count, times)?;
                }
            }
        }
        Ok(())
    }
}

fn endpoints(
    arena: &ExprArena,
    node: Node<'_, ExprData>,
    header: FoldHeader,
) -> Result<(Bound<UniformIdentity>, Bound<UniformIdentity>), BoundEnd> {
    let (lo, hi) = header.attach(node.children().skip(1));
    let identify = |bound: Bound<Node<'_, ExprData>>, end| match bound {
        Bound::Lit(n) => Ok(Bound::Lit(n)),
        Bound::Value(n) => match *n.get() {
            ExprData::Uniform(slot) => Ok(Bound::Value(arena.uniform_decl(slot).id)),
            _ => Err(end),
        },
    };
    Ok((identify(lo, BoundEnd::Lo)?, identify(hi, BoundEnd::Hi)?))
}

fn reductions<'a>(
    arena: &'a ExprArena,
    scopes: &SideTable<Variance>,
    include: impl Fn(Node<'a, ExprData>) -> bool,
    mut register: impl FnMut(Node<'a, ExprData>),
) -> Vec<Reduction> {
    let mut reductions = Vec::new();
    let mut ids = arena.dag().side_table(None);
    visit_fold_bodies(arena, scopes, |node, header, body| {
        if !include(node) {
            return;
        }
        let mut ops = [OpMap::<u32>::splat(0); ROWS.len()];
        let mut children = Vec::new();
        for &n in body {
            if matches!(n.get(), ExprData::Reduce(_)) {
                children.push(ids[n].expect("inner reduction precedes outer reduction"));
            } else {
                let own = row(scopes[n].without(Variance::BINDERS));
                let count = &mut ops[own][n.kind()];
                *count = count.checked_add(1).expect("fold body exceeds arena");
            }
        }
        ids[node] = Some(reductions.len());
        register(node);
        reductions.push(Reduction {
            bounds: endpoints(arena, node, header),
            header,
            axes: scopes[node],
            body: ops.map(|row| sparse(&row)),
            children: children.into_boxed_slice(),
        });
    });
    reductions
}

impl Reduction {
    // Project the two local coefficients separately, even when the combine
    // operation also occurs in the body. A cell sums at most four u32 counts
    // times a u64 and one u64 combine count. Only nesting can exceed u128.
    fn local(&self, schedule: FoldSchedule, steps: u64, combines: u64) -> OperationMatrix {
        let axes = self.axes.without(Variance::BINDERS);
        let mut result = OperationMatrix::default();
        for (i, entries) in self.body.iter().enumerate() {
            let target = schedule.row(axes, i);
            for entry in entries {
                result.rows[target][entry.op] += u128::from(steps) * u128::from(entry.count);
            }
        }
        result.rows[row(axes)][self.header.fold().combine_op()] += u128::from(combines);
        result
    }

    fn evaluate<T: Totals>(
        &self,
        n: u64,
        nested: &[Option<Result<T::Stored, MatrixError>>],
        local: impl FnOnce(u64, u64) -> Result<T, MatrixError>,
    ) -> Result<T, MatrixError> {
        if n == 0 {
            return Ok(T::default());
        }
        let mut m = local(n, n - 1)?;
        for &child in &self.children {
            let counts = nested[child]
                .as_ref()
                .expect("inner fold needs its remaining binder")
                .as_ref()
                .map_err(|&error| error)?;
            m.accumulate(counts.borrow(), u128::from(n), core::convert::identity)?;
        }
        Ok(m)
    }
}

// Both the per-site planner and the retained summary use this contraction.
// A child free in an outer binder contributes once per outer trip. A closed
// child already has an independent charge, even when several folds read it.
struct FoldWork<'a, F> {
    reductions: &'a [Reduction],
    trips: F,
}

impl<F: FnMut(usize, FoldHeader) -> Result<u64, MatrixError>> FoldWork<'_, F> {
    fn aggregate<T: Totals>(
        self,
        schedule: FoldSchedule,
        mut result: T,
        local: impl FnMut(usize, u64, u64) -> Result<T, MatrixError>,
    ) -> Result<T, MatrixError> {
        self.resolve(local, |_, axes, counts| {
            if !axes.depends_on_binder() {
                result.accumulate(counts?, 1, |own| schedule.row(axes, own))?;
            }
            Ok(())
        })?;
        Ok(result)
    }

    fn resolve<T: Totals>(
        self,
        mut local: impl FnMut(usize, u64, u64) -> Result<T, MatrixError>,
        mut visit: impl FnMut(usize, Variance, Result<&T, MatrixError>) -> Result<(), MatrixError>,
    ) -> Result<(), MatrixError> {
        let Self {
            reductions,
            mut trips,
        } = self;
        let mut nested = Vec::with_capacity(reductions.len());
        for (i, r) in reductions.iter().enumerate() {
            // Propagate overflow only when a reader demands this fold. An empty
            // enclosing fold contributes zero even if its body would overflow.
            let m = r.evaluate(trips(i, r.header)?, &nested, |steps, combines| {
                local(i, steps, combines)
            });
            visit(i, r.axes, m.as_ref().map_err(|&error| error))?;
            nested.push(r.axes.depends_on_binder().then(|| m.map(T::Stored::from)));
        }
        Ok(())
    }
}
/// Visit the matrix of each fold on a linked arena. Each operation keeps
/// its local spatial support. Invariant inputs outside this binder retain
/// their own identity and can be charged to other readers independently.
///
/// # Panics
/// The scope table must belong to this DAG. Counts must fit in u128.
pub fn visit_fold_work<'a>(
    arena: &'a ExprArena,
    scopes: &SideTable<Variance>,
    mut trips: impl FnMut(FoldHeader) -> u64,
    mut visit: impl FnMut(Node<'a, ExprData>, &OperationMatrix),
) {
    let mut nodes = Vec::new();
    let reductions = reductions(arena, scopes, |_| true, |n| nodes.push(n));
    FoldWork {
        reductions: &reductions,
        trips: |_, h| Ok(trips(h)),
    }
    .resolve(
        |i, steps, combines| Ok(reductions[i].local(FoldSchedule::Projected, steps, combines)),
        |i, _, matrix| {
            visit(nodes[i], matrix?);
            Ok(())
        },
    )
    .expect("operation count exceeds u128");
}

/// Child-before-parent walk over the distinct operations discharged by
/// each binder. Outer invariants may be reached through a nested reduction.
pub fn visit_fold_bodies<'a>(
    arena: &'a ExprArena,
    scopes: &SideTable<Variance>,
    mut visit: impl FnMut(Node<'a, ExprData>, FoldHeader, &[Node<'a, ExprData>]),
) {
    let dag = arena.dag();
    let mut seen = dag.side_table(None);
    let mut inputs = BTreeMap::new();
    let mut stack = Vec::new();
    let mut body = Vec::new();
    for node in dag.iter() {
        let ExprData::Reduce(header) = *node else {
            continue;
        };
        let id = arena.id_of(node);
        let index = header.fold().binder().var();
        let mut children = node.children();
        stack.push(children.next().expect("a fold has a body"));
        let mut outside: Vec<_> = children.collect();
        body.clear();
        while let Some(n) = stack.pop() {
            if seen[n] == Some(id) {
                continue;
            }
            seen[n] = Some(id);
            if !scopes[n].depends_on(index) {
                outside.push(n);
                continue;
            }
            body.push(n);
            if matches!(n.get(), ExprData::Reduce(_)) {
                let nested: &Vec<_> = inputs
                    .get(&arena.id_of(n))
                    .expect("inner fold precedes parent");
                stack.extend(nested.iter().copied());
            } else {
                stack.extend(n.children());
            }
        }
        visit(node, header, &body);
        inputs.insert(id, outside);
    }
}

/// A single fold over a uniform count. The three terms have multiplicities
/// one, N and max(N - 1, 0). No target price or trip estimate is stored.
pub struct UniformLoop {
    /// Dependency of the whole producer.
    pub result: Variance,
    /// Arithmetic outside the body.
    pub fixed: OperationMatrix,
    /// Arithmetic performed on every trip.
    pub step: OperationMatrix,
    /// One monoid operation between successive terms.
    pub combine: OperationMatrix,
    /// Remaining coordinate dependency after closing the binder.
    pub axes: Variance,
}

/// Structural reasons a one-dimensional count cannot describe this summary.
#[derive(Debug, Eq, PartialEq)]
pub enum UniformLoopError {
    /// Zero or multiple folds require another representation.
    FoldCount,
    /// The fold does not run from zero to this uniform in unit steps.
    Range,
}

impl OperationSummary {
    /// Separate repeated work without guessing a uniform. A nested or
    /// triangular domain never becomes a product of independent trip counts.
    ///
    /// # Errors
    /// Refuses multiple folds or a different bound, stride or lower end.
    pub fn uniform_loop(&self, bound: crate::Uniform) -> Result<UniformLoop, UniformLoopError> {
        let [r] = &*self.reductions else {
            return Err(UniformLoopError::FoldCount);
        };
        if r.bounds != Ok((Bound::Lit(0), Bound::Value(bound.identity()))) {
            return Err(UniformLoopError::Range);
        }
        Ok(UniformLoop {
            result: self.result,
            fixed: self.fixed(),
            step: r.local(FoldSchedule::Inline, 1, 0),
            combine: r.local(FoldSchedule::Inline, 0, 1),
            axes: r.axes,
        })
    }
}
