//! A bounded rank-two certificate in PixelFlow's real expression algebra.
//! The discovery code is independent of target instruction selection, any
//! previously saturated graph and the test oracle.
use crate::ir::{ExprArena, ExprData, ExprId, Kernel, Lit, OpKind, Variance, passes};
use crate::search::egraph::{
    EClassId, Limits, RuleSet, Saturation, SaturationStop, Vocabulary, insert,
};
use crate::search::math::algebra::{AddNeg, Involution};

type Block<T> = [[T; 3]; 3];
const MAX_EXACT: i64 = 1 << 24;
/// Small proof budget for an isolated rank-two search. These limits bound
/// derivative workspace and saturation independently of production search.
pub const LIMITS: Limits = Limits {
    iterations: 8,
    minted: 1024,
    applications: Some(64),
};

/// A failed witness is inconclusive except for a nonsingular 3×3 minor.
#[derive(Debug, PartialEq)]
pub enum Refusal {
    /// The input is outside the supported analytic fragment.
    NonAnalyticOrUnsupported(OpKind),
    /// The derivative DAG or proof search exceeded its budget.
    UnknownBudget,
    /// No global opposite-row relation was proved.
    UnknownRelation,
    /// The origin did not provide the required invertible minor.
    UnknownAnchor,
    /// A proof step needs more than exact small integer arithmetic.
    UnknownArithmetic,
    /// A nonsingular third-order block at the origin and its determinant.
    RankAtLeastThree(Block<i64>, i128),
}
type Check<T> = Result<T, Refusal>;
/// Evidence and separated expression in the real algebra. The consumer can
/// price both expressions without adding them to a production e-class.
pub struct Certificate {
    /// Value and first Y derivative along Y=0.
    pub u: [Kernel; 2],
    /// Value and first X derivative along X=0.
    pub v: [Kernel; 2],
    /// The two Y factors after applying the inverse minor.
    pub basis: [Kernel; 2],
    /// The sum of the two products of X and Y factors.
    pub reconstructed: Kernel,
    /// The leading derivative minor at the origin.
    pub anchor: [[i64; 2]; 2],
    /// The exact inverse of the minor.
    pub inverse: [[i64; 2]; 2],
    /// Indices i, j witnessing that row i equals the negative of row j.
    pub rows: (usize, usize),
    /// Every recorded application was audited against the one-rule allowlist.
    pub applications: u64,
}

// All nonzero constants folded by this experiment are exact small integers.
// No numerical samples or tolerance tests are equality witnesses.
fn integer(x: f32) -> Check<i64> {
    if x.is_finite() && x.fract() == 0. && x.abs() <= MAX_EXACT as f32 {
        Ok(x as i64)
    } else {
        Err(Refusal::UnknownArithmetic)
    }
}

fn admit(k: &Kernel) -> Check<()> {
    for n in k.root().descendants() {
        match n.get() {
            ExprData::Var(0 | 1) => {}
            ExprData::Const(Lit::Real(x)) => {
                integer(*x)?;
            }
            ExprData::Op(
                OpKind::Add
                | OpKind::Sub
                | OpKind::Mul
                | OpKind::Neg
                | OpKind::Sin
                | OpKind::Cos
                | OpKind::Exp,
            ) => {}
            _ => return Err(Refusal::NonAnalyticOrUnsupported(n.kind())),
        }
    }
    Ok(())
}

fn lit(a: &ExprArena, id: ExprId) -> Option<i64> {
    match *a.at(id) {
        ExprData::Const(Lit::Real(x)) => Some(integer(x).expect("admitted integer")),
        _ => None,
    }
}

fn restrict(a: &mut ExprArena, id: ExprId, coords: [ExprId; 2]) -> Check<ExprId> {
    let pulled = a.warp(id, coords);
    arithmetic(a, pulled)
}

// The only endpoint facts. Exp at zero is needed for the negative control.
// Integer arithmetic and unit laws also simplify the matrix product.
fn arithmetic(a: &mut ExprArena, id: ExprId) -> Check<ExprId> {
    let mut error = None;
    let root = passes::rebuild_arena(a, id, |a, d, kids| {
        let value = match (d, kids) {
            (ExprData::Op(OpKind::Sin), [p]) if lit(a, *p) == Some(0) => 0,
            (ExprData::Op(OpKind::Cos | OpKind::Exp), [p]) if lit(a, *p) == Some(0) => 1,
            (ExprData::Op(OpKind::Neg), [p]) => {
                if let ExprData::Op(OpKind::Neg) = a.at(*p).get() {
                    return Some(a.id_of(a.at(*p).kids()[0]));
                }
                -lit(a, *p)?
            }
            (ExprData::Op(op), [p, q]) => match (op, lit(a, *p), lit(a, *q)) {
                (OpKind::Add, Some(0), _) | (OpKind::Mul, Some(1), _) => return Some(*q),
                (OpKind::Add | OpKind::Sub, _, Some(0)) | (OpKind::Mul, _, Some(1)) => {
                    return Some(*p);
                }
                (OpKind::Mul, Some(0), _) | (OpKind::Mul, _, Some(0)) => 0,
                (OpKind::Add, Some(x), Some(y)) => x + y,
                (OpKind::Sub, Some(x), Some(y)) => x - y,
                (OpKind::Mul, Some(x), Some(y)) => x * y,
                _ => return None,
            },
            _ => return None,
        };
        if value.abs() > MAX_EXACT {
            error = Some(Refusal::UnknownArithmetic);
            return None;
        }
        Some(a.push_const(value as f32))
    });
    if let Some(e) = error {
        return Err(e);
    }
    Ok(root)
}

fn derive(a: &mut ExprArena, term: ExprId, axis: usize) -> ExprId {
    let coord = a.push_const(axis as f32);
    let d = a.push_binary(OpKind::Dwrt, term, coord);
    let result = passes::lower_dwrt(a, d).expect("derivative of an admitted analytic expression");
    assert!(
        a.at(result).descendants().all(|n| n.kind() != OpKind::Dwrt),
        "unresolved derivative"
    );
    result
}

fn jet(a: &mut ExprArena, root: ExprId, limit: usize) -> Check<Block<ExprId>> {
    let mut j = [[root; 3]; 3];
    for i in 0..3 {
        if i != 0 {
            j[i][0] = derive(a, j[i - 1][0], 0);
        }
        for k in 1..3 {
            j[i][k] = derive(a, j[i][k - 1], 1);
            if a.len() > limit {
                return Err(Refusal::UnknownBudget);
            }
        }
    }
    Ok(j)
}

struct Evidence {
    opposite: Option<(usize, usize)>,
    applications: u64,
}
fn row_proof(a: &mut ExprArena, j: Block<ExprId>, limits: Limits) -> Check<Evidence> {
    // Positive allowlist. Construct the graph directly, with a single
    // typed rule. No production optimizer, no retrieval of previous proofs.
    let allowed = RuleSet::new(vec![Involution::<AddNeg>::new()]);
    let mut graph = Saturation::over(allowed.clone());
    assert_eq!(graph.num_classes(), 0, "proof requires a fresh graph");
    assert_eq!(
        graph.application_count(),
        0,
        "unexpected prior equivalences"
    );
    assert_eq!(graph.rules().len(), 1);
    for i in graph.rules().indices() {
        assert_eq!(graph.rules().id(i), allowed.id(i));
        assert_eq!(graph.rules().rule(i).name(), "involution");
    }
    let mut enroll =
        |id| insert(a.term(id), &mut graph, Vocabulary::Runtime).expect("admit derivative");
    let positive: Block<EClassId> = j.map(|row| row.map(&mut enroll));
    // Try all opposite row pairs. The only candidates are the negatives
    // of derivatives just discovered, never the target decomposition.
    let negative = j.map(|row| {
        row.map(|id| {
            let inv = a.push_unary(OpKind::Neg, id);
            insert(a.term(inv), &mut graph, Vocabulary::Runtime).expect("admit sign")
        })
    });
    if graph.num_classes() > limits.minted {
        return Err(Refusal::UnknownBudget);
    }
    let stats = graph.saturate_budgeted(limits);
    let log = graph
        .provenance()
        .expect("the journal must be active for separation");
    assert_eq!(
        log.applications().count() as u64,
        graph.application_count(),
        "incomplete rule journal"
    );
    for (_, step) in log.applications() {
        assert_eq!(
            step.rule,
            allowed.id(step.rule_idx),
            "rule outside allowlist"
        );
    }
    if stats.stop != SaturationStop::Quiesced {
        return Err(Refusal::UnknownBudget);
    }
    for (i, neg) in negative.iter().enumerate() {
        for (k, pos) in positive.iter().enumerate().skip(i + 1) {
            let ids =
                core::array::from_fn::<_, 3, _>(|col| (graph.find(pos[col]), graph.find(neg[col])));
            if ids.iter().all(|(x, y)| x == y) {
                return Ok(Evidence {
                    opposite: Some((k, i)),
                    applications: graph.application_count(),
                });
            }
        }
    }
    Ok(Evidence {
        opposite: None,
        applications: graph.application_count(),
    })
}

fn determinant(t: Block<i64>) -> i128 {
    // Constant lower-bound witness only. The symbolic determinant is never expanded.
    let [[a, b, c], [d, e, f], [g, h, i]] = t.map(|r| r.map(i128::from));
    a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
}

fn fragment(a: &ExprArena, id: ExprId) -> Kernel {
    let mut b = ExprArena::new();
    let out = b.splice(a, id);
    Kernel::from_parts(b, out)
}

fn dot(a: &mut ExprArena, l: [ExprId; 2], r: [ExprId; 2]) -> Check<ExprId> {
    let [p, q] = [0, 1].map(|i| a.push_binary(OpKind::Mul, l[i], r[i]));
    let sum = a.push_binary(OpKind::Add, p, q);
    arithmetic(a, sum)
}

/// If two symbolic rows are opposites everywhere then the determinant
/// vanishes. For analytic inputs this bounds separation rank by two.
/// A nonsingular minor at the origin gives the reverse bound and a
/// basis of unrestricted derivative slices. This is an analytic lemma,
/// never a rule licensing a change to rounded floating point programs.
///
/// # Errors
/// Returns a [`Refusal`] outside the analytic fragment, on an exhausted
/// budget or when the available witnesses do not certify rank two.
///
/// # Panics
/// A malformed expression, incomplete proof journal or an inconsistent
/// symbolic and integer witness is a compiler invariant violation.
pub fn discover(input: &Kernel, limits: Limits) -> Result<Certificate, Refusal> {
    let field = input.linked();
    admit(&field)?;
    let mut a = ExprArena::new();
    let root = a.splice_term(field.term());
    // All derivatives are resolved in the free coordinates first.
    if a.len() > limits.minted {
        return Err(Refusal::UnknownBudget);
    }
    let j = jet(&mut a, root, limits.minted)?;
    let upper = row_proof(&mut a, j, limits)?;
    let zero = a.push_const(0.);
    let mut at = [[0_i64; 3]; 3];
    for i in 0..3 {
        for k in 0..3 {
            let id = restrict(&mut a, j[i][k], [zero, zero])?;
            at[i][k] = lit(&a, id).ok_or(Refusal::UnknownAnchor)?;
        }
    }
    let d3 = determinant(at);
    if d3 != 0 {
        assert!(
            upper.opposite.is_none(),
            "nonzero minor contradicts row proof"
        );
        return Err(Refusal::RankAtLeastThree(at, d3));
    }
    let anchor = [[at[0][0], at[0][1]], [at[1][0], at[1][1]]];
    let [[p, q], [r, s]] = anchor;
    let d = p * s - q * r;
    if d == 0 {
        return Err(Refusal::UnknownAnchor);
    }
    let rows = upper.opposite.ok_or(Refusal::UnknownRelation)?;
    // Analytic product domain + global upper bound + invertible
    // derivative minor: the two derivative slices form a basis.
    let adj = [[s, -q], [-r, p]];
    if adj.iter().flatten().any(|v| v % d != 0) {
        return Err(Refusal::UnknownArithmetic);
    }
    let inverse = adj.map(|row| row.map(|v| v / d));
    let x = a.push_var(0);
    let y = a.push_var(1);
    let u = [
        restrict(&mut a, j[0][0], [x, zero])?,
        restrict(&mut a, j[0][1], [x, zero])?,
    ];
    let v = [
        restrict(&mut a, j[0][0], [zero, y])?,
        restrict(&mut a, j[1][0], [zero, y])?,
    ];
    let m = inverse.map(|row| row.map(|v| a.push_const(v as f32)));
    let basis = [dot(&mut a, m[0], v)?, dot(&mut a, m[1], v)?];
    let out = dot(&mut a, u, basis)?;
    for id in u {
        assert_eq!(a.at(id).variance().without(Variance::X), Variance::CONST);
    }
    for id in v {
        assert_eq!(a.at(id).variance().without(Variance::Y), Variance::CONST);
    }
    let parts = |ids: [ExprId; 2]| ids.map(|id| fragment(&a, id));
    Ok(Certificate {
        u: parts(u),
        v: parts(v),
        basis: parts(basis),
        reconstructed: fragment(&a, out),
        anchor,
        inverse,
        rows,
        applications: upper.applications,
    })
}
