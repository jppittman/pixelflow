//! Operation counts of an immutable, linked expression. A cell records
//! multiplicity before any choice of traversal or hardware. The DAG owns
//! identity. A matrix describes one fixed choice of sharing.
use crate::{
    ExprArena, ExprData, FoldHeader, Kernel, Node, OpKind, SideTable, Variance, kind::OpMap,
    variance,
};
use alloc::{boxed::Box, collections::BTreeMap, vec::Vec};

/// Dependency rows in export order.
pub const ROWS: [Variance; 4] = [Variance::CONST, Variance::X, Variance::Y, Variance::COORDS];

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

    fn add(&mut self, i: usize, op: OpKind, n: u128) {
        self.rows[i][op] = self.rows[i][op]
            .checked_add(n)
            .expect("operation count exceeds u128");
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
                out.add(target, op, n);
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
    upper: Option<crate::arena::UniformIdentity>,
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
        trips: impl FnMut(FoldHeader) -> u64,
    ) -> OperationMatrix {
        let mut result = OperationMatrix::default();
        for (i, terms) in self.base.iter().enumerate() {
            for entry in terms {
                result.add(i, entry.op, u128::from(entry.count));
            }
        }
        resolve(&self.reductions, trips, |_, axes, counts| {
            if !axes.depends_on_binder() {
                result.accumulate(counts, 1, |own| match schedule {
                    FoldSchedule::Inline => row(axes),
                    FoldSchedule::Projected => own,
                });
            }
        });
        result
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

impl OperationMatrix {
    fn accumulate(&mut self, other: &Self, times: u128, target: impl Fn(usize) -> usize) {
        for (i, ops) in other.rows.iter().enumerate() {
            for (op, &count) in ops.iter() {
                if count != 0 {
                    self.add(
                        target(i),
                        op,
                        times
                            .checked_mul(count)
                            .expect("nested fold work exceeds u128"),
                    );
                }
            }
        }
    }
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
        let fold = header.fold();
        let upper = match (header.lo(), header.hi(), &*node.kids()) {
            (crate::Bound::Lit(0), crate::Bound::Value(()), [_, end])
                if fold == crate::Fold::new(fold.monoid(), fold.binder()) =>
            {
                match *end.get() {
                    ExprData::Uniform(slot) => Some(arena.uniform_decl(slot).id),
                    _ => None,
                }
            }
            _ => None,
        };
        reductions.push(Reduction {
            upper,
            header,
            axes: scopes[node],
            body: ops.map(|row| sparse(&row)),
            children: children.into_boxed_slice(),
        });
    });
    reductions
}

// Both the per-site planner and the retained summary use this contraction.
// A child free in an outer binder contributes once per outer trip. A closed
// child already has an independent charge, even when several folds read it.
fn resolve(
    reductions: &[Reduction],
    mut trips: impl FnMut(FoldHeader) -> u64,
    mut visit: impl FnMut(usize, Variance, &OperationMatrix),
) {
    let mut nested: Vec<Option<Box<OperationMatrix>>> = Vec::with_capacity(reductions.len());
    for (i, r) in reductions.iter().enumerate() {
        let mut m = OperationMatrix::default();
        let n = u128::from(trips(r.header));
        if n != 0 {
            let axes = row(r.axes.without(Variance::BINDERS));
            m.add(axes, r.header.fold().combine_op(), n - 1);
            for (j, entries) in r.body.iter().enumerate() {
                for entry in entries {
                    m.add(j, entry.op, n * u128::from(entry.count));
                }
            }
            for &child in &r.children {
                m.accumulate(
                    nested[child]
                        .as_deref()
                        .expect("inner fold needs its remaining binder"),
                    n,
                    core::convert::identity,
                );
            }
        }
        visit(i, r.axes, &m);
        nested.push(r.axes.depends_on_binder().then(|| Box::new(m)));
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
    trips: impl FnMut(FoldHeader) -> u64,
    mut visit: impl FnMut(Node<'a, ExprData>, &OperationMatrix),
) {
    let mut nodes = Vec::new();
    let reductions = reductions(arena, scopes, |_| true, |n| nodes.push(n));
    resolve(&reductions, trips, |i, _, matrix| visit(nodes[i], matrix));
}

// Child-before-parent walk over the distinct operations discharged by
// each binder. Outer invariants may be reached through a nested reduction.
fn visit_fold_bodies<'a>(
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
        if r.upper != Some(bound.identity()) {
            return Err(UniformLoopError::Range);
        }
        let fixed = self.matrix(|_| 0);
        let mut step = OperationMatrix::default();
        for e in r.body.iter().flatten() {
            step.add(row(r.axes), e.op, u128::from(e.count));
        }
        let mut combine = OperationMatrix::default();
        combine.add(row(r.axes), r.header.fold().combine_op(), 1);
        Ok(UniformLoop {
            result: self.result,
            fixed,
            step,
            combine,
            axes: r.axes,
        })
    }
}
