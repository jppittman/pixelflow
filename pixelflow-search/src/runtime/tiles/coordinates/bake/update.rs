//! A guarded positive scalar is also the guard. On a finite support, store
//! S(i,j,u) = if mask(i,j,u) then value(i,j,u) else 0. Only the *whole*
//! conditional is equivalent after replacing mask by S>0 and value by S.
//! The two substitutions must never escape separately into e-classes.
use super::*;
use pixelflow_ir::arena::BufferIdentity;

/// A closed set of live cell spans on the update lattice. Every address
/// outside the support must see a zero, including clamped external reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CellSpans(Rows);

impl CellSpans {
    /// Validate the exclusive row ends and the zero border at link time too.
    #[must_use]
    pub fn new(shape: [u32; 2], rows: Rows) -> Self {
        let [w, h] = shape;
        assert!(
            w >= 3 && h >= 3 && u64::from(w) * u64::from(h) <= INDEX_LIMIT,
            "invalid update extent"
        );
        assert_eq!(rows.len(), h as usize, "update span height mismatch");
        assert!(
            rows.first() == Some(&(0, 0)) && rows.last() == Some(&(0, 0)),
            "missing vertical border"
        );
        assert!(
            rows.iter()
                .all(|&(x, end)| (x, end) == (0, 0) || (x > 0 && x < end && end < w)),
            "invalid update span or horizontal border"
        );
        assert!(rows.iter().any(|&(x, end)| end > x), "empty update support");
        Self(rows)
    }
    /// Active half-open ranges in storage order.
    #[must_use]
    pub fn rows(&self) -> &[(u32, u32)] {
        &self.0
    }
    /// Number of changing values produced per update.
    #[must_use]
    pub fn samples(&self) -> u32 {
        self.0.iter().map(|&(x, end)| end - x).sum()
    }
}

/// Prepared in two stages. The immutable inputs are captured in the
/// producer during preparation. A binding only needs its remaining inputs.
pub struct CellUpdate {
    pub spans: CellSpans,
    pub captures: Vec<BakedCells>,
}

pub(crate) struct UpdateOffer {
    pub(crate) site: ExprId,
    pub(crate) residual: Kernel,
    pub(crate) decl: BufferDecl,
    pub(crate) producer: Kernel,
    pub(crate) update: CellUpdate,
}

impl Grid {
    fn bordered(mut self) -> Option<(Self, CellSpans)> {
        let [w, h] = self.shape;
        self.shape = [w.checked_add(2)?, h.checked_add(2)?];
        if u64::from(self.shape[0]) * u64::from(self.shape[1]) > INDEX_LIMIT {
            return None;
        }
        self.origin = self.origin.map(|v| v - 1);
        let spans = self.rows.as_deref().expect("a disk has row spans");
        let mut rows = Vec::with_capacity(spans.len() + 2);
        rows.push((0, 0));
        rows.extend(
            spans
                .iter()
                .map(|&(x, end)| if x == end { (0, 0) } else { (x + 1, end + 1) }),
        );
        rows.push((0, 0));
        let spans = CellSpans::new(self.shape, rows.into());
        self.rows = Some(Arc::clone(&spans.0));
        Some((self, spans))
    }
}

// The update traverses the entire proved support. That can include cells
// outside the current viewport and values beneath an inactive inner guard.
// Require every operation in the proposed producer to be defined there,
// independently of the current inputs and the source's narrower demand.
fn total_arithmetic(n: Term<'_>) -> bool {
    use OpKind::*;
    match n.kind() {
        Add | Sub | Mul | Neg | Abs | Min | Max | Floor | Ceil | MulAdd | Sin | Cos => true,
        Div => literal(n.kids()[1]).is_some_and(|r| r.0 != 0),
        Sqrt => {
            let v = n.kids()[0];
            v.kind() == Add
                && v.children()
                    .all(|c| c.kind() == Mul && c.kids()[0] == c.kids()[1])
        }
        _ => false,
    }
}

fn total_update(k: &Kernel) -> bool {
    use OpKind::*;
    k.root().descendants().all(|n| match *n {
        ExprData::Var(0..=1)
        | ExprData::Uniform(_)
        | ExprData::Const(Lit::Real(_) | Lit::Mask(_)) => true,
        ExprData::Op(If | Gt | Ge | Lt | Le | BitAnd | BitOr | BitXor) => true,
        ExprData::Op(_) => total_arithmetic(n),
        _ => false,
    })
}

// The second schedule factors at the boundary between label-only and
// binding-dependent work. Keep masks typed. In particular a comparison
// consumes a captured real value rather than storing mask bits as reals.
fn factor(k: &Kernel, grid: &Grid) -> Option<(Kernel, Vec<BakedCells>)> {
    let mut a = ExprArena::new();
    let root = a.splice_term(k.term());
    let mut closed = a.dag().side_table(false);
    let mut frontier = std::collections::BTreeSet::new();
    for n in a.dag().iter() {
        // A lifted fragment may be evaluated in a formerly inactive arm.
        // Restrict partial operations to provably defined cases.
        closed[n] = match *n {
            ExprData::Const(Lit::Real(_)) | ExprData::Var(0..=1) => true,
            ExprData::Op(_) if n.children().all(|c| closed[c]) => total_arithmetic(n),
            _ => false,
        };
        if !closed[n] {
            for c in n.children() {
                if closed[c] && c.has_var() && !c.is_leaf() {
                    frontier.insert(a.id_of(c));
                }
            }
        }
    }
    if frontier.is_empty() {
        return None;
    }
    let mut out = ExprArena::new();
    let x = out.push_var(0);
    let y = out.push_var(1);
    let mut cuts = Vec::new();
    let mut captures = Vec::new();
    for id in frontier {
        let decl = BufferDecl {
            id: BufferIdentity::mint(),
            width: grid.shape[0],
            height: grid.shape[1],
        };
        let slot = out.declare_buffer(decl);
        cuts.push((id, out.push_gather(slot, x, y)));
        let mut body = ExprArena::new();
        let value = body.splice(&a, id);
        captures.push(BakedCells {
            decl,
            producer: Kernel::from_parts(body, value),
            rows: grid.rows.clone(),
        });
    }
    let r = out.splice_replacing(&a, root, &cuts);
    Some((Kernel::from_parts(out, r), captures))
}

impl CellField<'_> {
    fn guard_body(&self, mask: ExprId, labels: [ExprId; 2]) -> Option<Kernel> {
        // Cut both labels. Any remaining coordinate, table, binder or opaque
        // call defeats this projection. Scalar frame arguments remain live.
        let a = self.arena;
        let mut check = ExprArena::new();
        let zero = check.push_const(0.);
        let test = check.splice_replacing(a, mask, &labels.map(|id| (id, zero)));
        if check.at(test).descendants().any(|n| {
            !matches!(
                *n,
                ExprData::Const(_) | ExprData::Uniform(_) | ExprData::Op(_)
            )
        }) {
            return None;
        }
        let mut body = ExprArena::new();
        let x = body.push_var(0);
        let y = body.push_var(1);
        let r = body.splice_replacing(a, mask, &[(labels[0], x), (labels[1], y)]);
        Some(self.domain.close(body, r))
    }

    pub(super) fn updates(&self, gates: Vec<(ExprId, Disk)>) -> Vec<UpdateOffer> {
        let a = self.arena;
        let sites = self.sites;
        let cells = self.cells;
        let mut offers = Vec::new();
        if gates.is_empty() {
            return offers;
        }
        let candidates: BTreeMap<_, _> = sites
            .iter()
            .filter(|s| {
                let n = a.at(s.id);
                n.kind() == OpKind::Max && n.children().any(|c| positive(c).is_some())
            })
            .map(|s| (s.id, s))
            .collect();
        for (id, disk) in gates {
            let branch = a.at(id);
            if branch.free_index().is_some() {
                continue;
            }
            let arms = branch.kids();
            let Some(mask) = self.guard_body(a.id_of(arms[0]), disk.labels) else {
                continue;
            };
            let Some((grid, spans)) = disk.grid().and_then(Grid::bordered) else {
                continue;
            };
            for value in arms[1].descendants() {
                let Some(&site) = candidates.get(&a.id_of(value)) else {
                    continue;
                };
                if site.labels != disk.labels.map(Some) {
                    continue;
                }
                let body = &cells[&site.id]
                    .persistent
                    .as_ref()
                    .expect("missing closed cell body")
                    .body;
                let gated = mask.select(body, 0.);
                if gated.uniforms().is_empty() || !total_update(&gated) {
                    continue;
                }
                let (direct, address, [x, y]) = grid.absolute(a, site, &gated);
                let lifted = factor(&direct, &grid);
                for (producer, captures) in std::iter::once((direct, Vec::new())).chain(lifted) {
                    let decl = BufferDecl {
                        id: BufferIdentity::mint(),
                        width: grid.shape[0],
                        height: grid.shape[1],
                    };
                    let mut read = address.clone();
                    let slot = read.declare_buffer(decl);
                    let scalar = read.push_gather(slot, x, y);
                    let zero = read.push_const(0.);
                    let condition = read.push_binary(OpKind::Gt, scalar, zero);
                    let yes = read.splice_replacing(a, a.id_of(arms[1]), &[(site.id, scalar)]);
                    let no = read.splice(a, a.id_of(arms[2]));
                    let root = read.push_ternary(OpKind::If, condition, yes, no);
                    offers.push(UpdateOffer {
                        site: id,
                        decl,
                        producer,
                        residual: Kernel::from_parts(read, root),
                        update: CellUpdate {
                            spans: spans.clone(),
                            captures,
                        },
                    });
                }
            }
        }
        offers
    }
}

#[cfg(test)]
#[test]
fn update_requires_a_closed_guard_and_strictly_positive_scalar() {
    use pixelflow_ir::Uniform;
    let motion = Uniform::new(0.).kernel();
    let g = Uniform::new(0.).kernel();
    let k = Kernel::constant;
    let label = |a: Kernel| a.sub(&motion).div(&k(8.)).floor();
    let x = label(Kernel::x());
    let y = label(Kernel::y());
    let distance = x.mul(&k(8.)).hypot(&y.mul(&k(8.)));
    let bound = |amount: &Kernel| amount.mul(&k(20.)).sub(&distance.div(&k(1.))).gt(&k(0.));
    let gate = bound(&g.min(&k(1.)));
    let raw = x.add(&y).sin().add(&g);
    let positive = raw.max(&k(0.25));
    let count = |mask: &Kernel, value: &Kernel, filter: bool| {
        let mut a = ExprArena::new();
        let d = a.splice_term(distance.term());
        let root = a.splice_term(mask.select(Kernel::x().mul(value), 0.).term());
        Domain {
            extent: [128, 128],
            varies: &|_| true,
            filtered: &|id| filter && d == id,
        }
        .options(&a, root, Coordinates::Update)
        .2
        .len()
    };
    assert!(count(&gate, &positive, false) > 0);
    assert_eq!(count(&gate, &positive, true), 0);
    // The disk includes negative labels even if this frame never visits them.
    let partial = x.sqrt().add(&y).add(&g).max(&k(0.25));
    assert_eq!(count(&gate, &partial, false), 0);
    let nested = x.gt(&k(0.)).select(&partial, 17.);
    assert_eq!(count(&gate, &nested, false), 0);
    assert_eq!(count(&gate, &raw.max(&k(0.)), false), 0);
    assert_eq!(count(&bound(&g), &positive, false), 0);
    assert_eq!(
        count(&gate.and(&Kernel::x().gt(&k(1.))), &positive, false),
        0
    );
}
