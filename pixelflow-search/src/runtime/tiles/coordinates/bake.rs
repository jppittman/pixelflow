//! An immutable table is a function of integer labels alone. Its support
//! must cover every reader for every binding. The proof never consults a
//! frame sample. A gather clamps outside the rectangle, where the result
//! must be unobservable even after substituting all the other winners.
use super::*;
use std::sync::Arc;

mod joint;
mod nonlinear;
mod update;
pub(crate) use update::UpdateOffer;
pub use update::{CellSpans, CellUpdate};
type Rows = Arc<[(u32, u32)]>;

/// A selected closed table. The loader receives only its ordinary buffer.
pub struct BakedCells {
    /// Binding in the selected residual.
    pub decl: BufferDecl,
    /// Function on zero-based integer offsets, with every capture closed.
    pub producer: Kernel,
    /// Exact active spans by row, or the whole rectangle.
    pub rows: Option<Rows>,
}
impl BakedCells {
    /// Number of producer evaluations, excluding storage padding.
    #[must_use]
    pub fn samples(&self) -> u32 {
        samples(self.decl, &self.rows)
    }
}

pub(crate) struct BakedOffer {
    pub(crate) projection: Projection,
    rows: Option<Rows>,
}

fn samples(decl: BufferDecl, rows: &Option<Rows>) -> u32 {
    rows.as_ref().map_or_else(
        || {
            decl.width
                .checked_mul(decl.height)
                .expect("cell count overflow")
        },
        |spans| spans.iter().map(|r| r.1 - r.0).sum(),
    )
}

impl BakedOffer {
    pub(crate) fn samples(&self) -> u32 {
        samples(self.projection.producers[0].0, &self.rows)
    }
    pub(crate) fn split(self) -> (Kernel, BakedCells) {
        let Projection {
            residual,
            mut producers,
            ..
        } = self.projection;
        assert_eq!(producers.len(), 1, "a baked cut requires one table");
        let (decl, producer) = producers.pop().expect("missing AOT producer");
        (
            residual,
            BakedCells {
                decl,
                producer,
                rows: self.rows,
            },
        )
    }
}

type Term<'a> = Node<'a, ExprData>;
fn literal(n: Term<'_>) -> Option<Rate> {
    match *n {
        ExprData::Const(Lit::Real(x)) => Rate::literal(x),
        _ => None,
    }
}
fn total_arithmetic(n: Term<'_>) -> bool {
    use OpKind::*;
    let is_total_primitive = |op: OpKind| {
        matches!(
            op,
            Add | Sub | Mul | Neg | Abs | Min | Max | Floor | Ceil | Sin | Cos
        )
    };
    let op = n.kind();
    if is_total_primitive(op) || op.meaning().is_some_and(|m| m.all_ops(is_total_primitive)) {
        return true;
    }
    match op {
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

fn positive(n: Term<'_>) -> Option<Rate> {
    literal(n).filter(|r| r.0 > 0)
}

// A literal upper bound follows either argument of Min and scales through
// multiplication by a positive literal. Uniform defaults imply no bounds.
fn upper(mut n: Term<'_>) -> Option<Rate> {
    let mut scale = Rate::ONE;
    loop {
        if let Some(v) = positive(n) {
            return v.product(scale);
        }
        let k = n.kids();
        match n.kind() {
            OpKind::Min => return positive(k[1]).or_else(|| positive(k[0]))?.product(scale),
            OpKind::Mul => {
                let i = usize::from(positive(k[0]).is_none());
                scale = scale.product(positive(k[i])?)?;
                n = k[1 - i];
            }
            _ => return None,
        }
    }
}

/// Integer lattice preimage of a disk. Using the integer squared-distance
/// ceiling retains the strict inequality even when the radius is fractional.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
struct Disk {
    labels: [ExprId; 2],
    axes: [(i64, i64); 2],
    limit: i64,
}

fn integer(n: Term<'_>) -> Option<i64> {
    let Rate(x, 1) = literal(n)? else { return None };
    Some(x)
}

fn square<'a>(n: Term<'a>) -> Option<(Term<'a>, (i64, i64))> {
    if n.kind() != OpKind::Mul || n.kids()[0] != n.kids()[1] {
        return None;
    }
    let mut d = n.kids()[0];
    let mut offset = 0;
    if d.kind() == OpKind::Add {
        offset = integer(d.kids()[1])?;
        d = d.kids()[0];
    }
    if d.kind() != OpKind::Mul {
        return None;
    }
    let i = usize::from(integer(d.kids()[0]).is_none());
    let stride = integer(d.kids()[i])?;
    let label = d.kids()[1 - i];
    (stride > 0 && label.kind() == OpKind::Floor).then_some((label, (stride, offset)))
}

impl Disk {
    fn parse(a: &ExprArena, norm: Term<'_>, radius: Rate) -> Option<Self> {
        if norm.kind() != OpKind::Sqrt {
            return None;
        }
        let sum = norm.kids()[0];
        if sum.kind() != OpKind::Add {
            return None;
        }
        let (x, sx) = square(sum.kids()[0])?;
        let (y, sy) = square(sum.kids()[1])?;
        let Rate(num, den) = radius.product(radius)?;
        let limit = num.checked_add(den - 1)? / den;
        (limit > 0).then_some(Self {
            labels: [a.id_of(x), a.id_of(y)],
            axes: [sx, sy],
            limit,
        })
    }

    // Integer labels where |step*i+offset| <= floor(sqrt(b)).
    fn interval(&self, axis: usize, b: i64) -> Option<(i64, i64)> {
        let (s, o) = self.axes[axis];
        let r = b.checked_isqrt()?;
        let lo = o.checked_add(r)?.div_euclid(s).checked_neg()?;
        let hi = r.checked_sub(o)?.div_euclid(s);
        (lo <= hi && lo >= -i64::from(CENTER_LIMIT) && hi <= i64::from(CENTER_LIMIT))
            .then_some((lo, hi))
    }

    fn grid(&self) -> Option<Grid> {
        let budget = self.limit - 1;
        let (x0, x1) = self.interval(0, budget)?;
        let (y0, y1) = self.interval(1, budget)?;
        let w = u32::try_from(x1 - x0 + 1).ok()?;
        let h = u32::try_from(y1 - y0 + 1).ok()?;
        if u64::from(w) * u64::from(h) > INDEX_LIMIT {
            return None;
        }
        let (s, o) = self.axes[1];
        let mut rows = Vec::new();
        for j in y0..=y1 {
            let y = s.checked_mul(j)?.checked_add(o)?;
            let remaining = budget.checked_sub(y.checked_mul(y)?)?;
            let span = match self.interval(0, remaining) {
                Some((left, right)) => (
                    u32::try_from(left - x0).ok()?,
                    u32::try_from(right - x0 + 1).ok()?,
                ),
                None => (0, 0),
            };
            rows.push(span);
        }
        rows.iter().any(|r| r.1 > r.0).then(|| Grid {
            origin: [x0, y0],
            shape: [w, h],
            rows: Some(rows.into()),
        })
    }
}

/// How much of a predicate must retain its original demand for the proof to hold.
#[derive(Clone, Copy, PartialEq)]
enum Protection {
    None,
    Node,
    Subgraph,
}

// Prove that a true predicate requires a bounded norm. The protected
// terms must still compute the bound outside it. A nonnegative penalty
// may itself be a capture, since clamped reads and zero padding preserve
// nonnegativity. Its internal subtraction may not be independently cut.
fn gate(a: &ExprArena, mut mask: Term<'_>, protection: &mut SideTable<Protection>) -> Option<Disk> {
    use OpKind::*;
    let zero = |n| literal(n) == Some(Rate(0, 1));
    if mask.kind() == BitAnd {
        return gate(a, mask.kids()[0], protection).or_else(|| gate(a, mask.kids()[1], protection));
    }
    if mask.kind() != Gt || !zero(mask.kids()[1]) {
        return None;
    }
    mask = mask.kids()[0];
    let mut protect = vec![];
    let mut roots = vec![];
    let disk = loop {
        let k = mask.kids();
        protect.push(mask);
        match mask.kind() {
            Min => mask = k[0],
            Max if zero(k[1]) => mask = k[0],
            Mul if positive(k[1]).is_some() => mask = k[0],
            Sub if k[1].kind() == Div => {
                let q = k[1].kids();
                let radius = upper(k[0])?.product(positive(q[1])?)?;
                roots.push(mask);
                break Disk::parse(a, q[0], radius)?;
            }
            Sub => {
                let mut penalty = k[1];
                if penalty.kind() == Mul && positive(penalty.kids()[1]).is_some() {
                    penalty = penalty.kids()[0];
                }
                if penalty.kind() != Sub {
                    return None;
                }
                let p = penalty.kids();
                if p[1].kind() != Floor || p[1].kids()[0] != p[0] {
                    return None;
                }
                roots.push(p[1]);
                mask = k[0];
            }
            _ => return None,
        }
    };
    for n in protect {
        if protection[n] == Protection::None {
            protection[n] = Protection::Node;
        }
    }
    for n in roots {
        protection[n] = Protection::Subgraph;
    }
    Some(disk)
}

#[derive(Clone, Copy, Default)]
enum Demand {
    #[default]
    Dead,
    Inside(Disk),
    All,
}
impl Demand {
    fn include(&mut self, other: Self) {
        *self = match (*self, other) {
            (Self::Dead, d) | (d, Self::Dead) => d,
            (Self::Inside(a), Self::Inside(b)) if a == b => Self::Inside(a),
            _ => Self::All,
        }
    }
}

fn demand(a: &ExprArena, frame: &Readers) -> (SideTable<Demand>, Vec<(ExprId, Disk)>) {
    let mut gates = Vec::new();
    let mut need = a.dag().side_table(Demand::Dead);
    let mut protection = a.dag().side_table(Protection::None);
    need[a.at(frame.root)] = Demand::All;
    for n in a.dag().iter().rev() {
        if matches!(need[n], Demand::Dead) {
            continue;
        }
        let d = need[n];
        // The disk is an implication about the original predicate. A second
        // winner interpolating even one of its operands can make it true
        // outside that support. Propagate ordinary demand through that branch.
        if n.kind() == OpKind::If
            && !frame.interpolated[n.kids()[0]]
            && let Some(disk) = gate(a, n.kids()[0], &mut protection)
        {
            let k = n.kids();
            gates.push((a.id_of(n), disk));
            need[k[0]].include(Demand::Inside(disk));
            need[k[1]].include(Demand::Inside(disk));
            need[k[2]].include(d);
        } else {
            for c in n.children() {
                need[c].include(d);
            }
        }
    }
    // Keep the distance, its bound and the operands establishing the sign
    // of penalties exact. Shared dependencies receive the strongest demand.
    for n in a.dag().iter().rev() {
        if protection[n] != Protection::None {
            need[n] = Demand::All;
        }
        if protection[n] == Protection::Subgraph {
            for c in n.children() {
                protection[c] = Protection::Subgraph;
            }
        }
    }
    (need, gates)
}

#[derive(Clone)]
struct Grid {
    origin: [i64; 2],
    shape: [u32; 2],
    rows: Option<Rows>,
}

// Supply absolute labels independently of any frame origin. Each table is
// still indexed by local offsets on the ordinary zero-based producer ABI.
impl Grid {
    fn absolute(&self, a: &ExprArena, site: &Site, h: &Kernel) -> (Kernel, ExprArena, [ExprId; 2]) {
        let mut read = ExprArena::new();
        let mut body = ExprArena::new();
        let mut offsets = vec![];
        let addresses = core::array::from_fn(|i| {
            let Some(id) = site.labels[i] else {
                assert_eq!(self.shape[i], 1, "non-unit extent without a label");
                return read.push_const(0.);
            };
            let label = read.splice(a, id);
            let base = read.push_const(self.origin[i] as f32);
            let origin = body.push_const(self.origin[i] as f32);
            let axis = u8::try_from(i).expect("invalid cell axis");
            let j = body.push_var(axis);
            offsets.push((axis, body.push_binary(OpKind::Add, origin, j)));
            read.push_binary(OpKind::Sub, label, base)
        });
        let h = body.splice_term(h.term());
        let value = body.substitute_vars_with(h, &offsets);
        (Kernel::from_parts(body, value), read, addresses)
    }
}

/// The coordinate cuts of a linked field, before any table wins.
/// Both immutable captures and varying updates use these exact labels.
pub(super) struct CellField<'a> {
    pub(super) domain: &'a Domain<'a>,
    pub(super) arena: &'a ExprArena,
    pub(super) sites: &'a [Site],
    pub(super) cells: &'a BTreeMap<ExprId, Projection>,
}
impl CellField<'_> {
    pub(super) fn offers(
        &self,
        frame: &Readers,
        mode: Coordinates,
    ) -> (BTreeMap<ExprId, BakedOffer>, Vec<UpdateOffer>) {
        let a = self.arena;
        let sites = self.sites;
        let cells = self.cells;
        let (need, gates) = demand(a, frame);
        let updates = if matches!(mode, Coordinates::Update) {
            self.updates(gates)
        } else {
            Vec::new()
        };
        let mut disks = BTreeMap::new();
        let mut shared = BTreeMap::new();
        let mut offers = BTreeMap::new();
        for site in sites {
            let p = &cells[&site.id];
            let cue = p.persistent.as_ref().expect("missing absolute cell body");
            if !cue.body.uniforms().is_empty() {
                continue;
            }
            let [(old, table)] = p.producers.as_slice() else {
                panic!("expected one cell producer")
            };
            let supported = match need[a.at(site.id)] {
                Demand::Inside(disk) if disk.labels.map(Some) == site.labels => {
                    disks.entry(disk).or_insert_with(|| disk.grid()).clone()
                }
                _ => None,
            };
            let (producer, mut read, [x, y], shape, rows) = if let Some(grid) = supported {
                let (k, r, addr) = grid.absolute(a, site, &cue.body);
                (k, r, addr, grid.shape, grid.rows)
            } else if table.uniforms().is_empty() {
                let mut r = ExprArena::new();
                let mut original = ExprArena::new();
                let root = original.splice_term(p.residual.term());
                let addr = [1, 2]
                    .map(|i| r.splice(&original, original.id_of(original.at(root).kids()[i])));
                (table.clone(), r, addr, [old.width, old.height], None)
            } else {
                continue;
            };
            assert!(
                producer.uniforms().is_empty() && producer.buffers().is_empty(),
                "AOT producer not closed"
            );
            let key = (producer.term().key(), shape, rows.clone());
            let (decl, prior) = shared.entry(key).or_insert_with(|| {
                (
                    BufferDecl {
                        id: BufferIdentity::mint(),
                        width: shape[0],
                        height: shape[1],
                    },
                    producer.clone(),
                )
            });
            assert_eq!(
                prior.term().canonical(),
                producer.term().canonical(),
                "AOT producer key collision"
            );
            let buf = read.declare_buffer(*decl);
            let r = read.push_gather(buf, x, y);
            let projection = Projection {
                residual: Kernel::from_parts(read, r),
                producers: vec![(*decl, producer)],
                persistent: None,
            };
            assert!(
                offers
                    .insert(site.id, BakedOffer { projection, rows })
                    .is_none(),
                "duplicate AOT offer"
            );
        }
        (offers, updates)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_ir::Uniform;

    fn lookup(field: &Kernel, target: &Kernel) -> Option<BakedCells> {
        let mut a = ExprArena::new();
        let id = a.splice_term(target.term());
        let root = a.splice_term(field.term());
        Domain {
            extent: [960, 540],
            varies: &|_| true,
            filtered: &|_| false,
        }
        .options(&a, root, Coordinates::Bake)
        .1
        .remove(&id)
        .map(|o| o.split().1)
    }

    #[test]
    fn a_filtered_distance_can_activate_a_cell_outside_the_proved_disk() {
        let k = Kernel::constant;
        let motion = Uniform::new(0.25).kernel();
        let u = Kernel::x().sub(&motion);
        let x = u.floor();
        let y = Kernel::y().floor();
        let distance = x.mul(&k(1.)).hypot(&y.mul(&k(1.)));
        let shade = x.add(&y).sin();
        let mask = k(5.).sub(&distance.div(&k(1.))).gt(&k(0.));
        let unrelated = u.sin();
        let field = mask.select(&shade, 0.).add(&unrelated);

        // At (5.5, 0.5), the translated x is 5.25. The label 5 is
        // outside the disk, but the interpolated distance 4.75 passes.
        // Mark the linked distance site exactly as filtered placement does.
        let mut a = ExprArena::new();
        let id = a.splice_term(shade.term());
        let d = a.splice_term(distance.term());
        let other = a.splice_term(unrelated.term());
        let root = a.splice_term(field.term());
        let options = |site| {
            Domain {
                extent: [16, 16],
                varies: &|_| true,
                filtered: &|n| n == site,
            }
            .options(&a, root, Coordinates::Bake)
        };

        let (ordinary, captured, _) = options(d);
        assert!(ordinary.contains_key(&id), "full moving grid stays legal");
        assert!(
            !captured.contains_key(&id),
            "interpolation invalidates the disk"
        );
        assert_eq!(options(other).1[&id].samples(), 69, "unrelated filter");
    }

    #[test]
    fn interpolating_a_label_or_its_operand_invalidates_only_dependent_addresses() {
        let motion = Uniform::new(0.25).kernel();
        let u = Kernel::x().sub(&motion);
        let label = u.floor();
        let shade = label.sin();
        let independent = Kernel::y().floor().cos();
        let field = shade.add(&independent);
        let mut a = ExprArena::new();
        let x = a.splice_term(shade.term());
        let y = a.splice_term(independent.term());
        let inputs = [&u, &label].map(|k| a.splice_term(k.term()));
        let root = a.splice_term(field.term());
        for site in inputs {
            let (ordinary, baked, _) = Domain {
                extent: [16, 16],
                varies: &|_| true,
                filtered: &|n| n == site,
            }
            .options(&a, root, Coordinates::Bake);
            assert!(!ordinary.contains_key(&x));
            assert!(!baked.contains_key(&x));
            assert!(ordinary.contains_key(&y));
            assert_eq!(baked[&y].samples(), 16);
        }
    }

    #[test]
    fn radial_proof_uses_the_bound_and_every_reader() {
        let k = Kernel::constant;
        let motion = Uniform::new(3.).kernel();
        let growth = Uniform::new(0.5).kernel();
        let label = |x: Kernel| x.sub(&motion).div(&k(60.)).floor();
        let x = label(Kernel::x());
        let y = label(Kernel::y());
        let center = |x: &Kernel| x.mul(&k(60.)).add(&k(30.));
        let distance = center(&x).hypot(&center(&y));
        let seed = x.mul(&k(7.)).add(&y.mul(&k(131.)));
        let penalty = seed.sin().fract();
        let shade = seed.cos().sin();
        let gate = |g: &Kernel, p: &Kernel| {
            g.mul(&k(1.6))
                .sub(&distance.div(&k(200.)))
                .sub(&p.mul(&k(0.25)))
                .mul(&k(3.))
                .clamp(&k(0.), &k(1.))
                .gt(&k(0.))
        };
        let bound = growth.min(&k(1.));
        let mask = gate(&bound, &penalty).and(&penalty.lt(&k(0.9)));
        let field = mask.select(&shade, 0.);
        let recipe = lookup(&field, &shade).expect("bounded shade");
        assert_eq!([recipe.decl.width, recipe.decl.height], [10, 10]);
        assert_eq!(recipe.samples(), 88);
        assert!(recipe.producer.uniforms().is_empty());
        assert_eq!(
            lookup(&field, &penalty)
                .expect("nonnegative penalty")
                .samples(),
            88
        );
        assert!(lookup(&field, &distance).is_none());
        assert!(lookup(&field, &seed).is_none());
        assert!(lookup(&field.add(&shade), &shade).is_none());
        assert!(lookup(&gate(&growth, &penalty).select(&shade, 0.), &shade).is_none());
        assert!(lookup(&gate(&bound, &seed).select(&shade, 0.), &shade).is_none());
        let changing = shade.add(&growth);
        assert!(lookup(&mask.select(&changing, 0.), &changing).is_none());
        assert!(lookup(&mask.select(0., &shade), &shade).is_none());
    }

    #[test]
    fn strict_disk_boundary_and_negative_origin() {
        let x = Kernel::x().floor();
        let y = Kernel::y().floor();
        let k = Kernel::constant;
        let d = x.mul(&k(1.)).hypot(&y.mul(&k(1.)));
        let shade = x.add(&y).sin();
        let zero = k(0.);
        let field = k(5.).sub(&d.div(&k(1.))).gt(&zero).select(&shade, 0.);
        let r = lookup(&field, &shade).unwrap();
        assert_eq!([r.decl.width, r.decl.height], [9, 9]);
        assert_eq!(r.samples(), 69);
        assert_eq!(r.rows.as_ref().unwrap()[0], (2, 7));
    }

    #[test]
    fn neg_mul_add_is_total_arithmetic_and_receives_baked_table_offer() {
        // 1D: `Sin(NegMulAdd(floor(x), 2.0, 3.0))` vs unfused `Sin(3.0 - floor(x) * 2.0)`
        let check_1d = |fused: bool| {
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let y = a.push_var(1);
            let xf = a.push_unary(OpKind::Floor, x);
            let two = a.push_const(2.0);
            let three = a.push_const(3.0);
            let expr = if fused {
                a.push_ternary(OpKind::NegMulAdd, xf, two, three)
            } else {
                let prod = a.push_binary(OpKind::Mul, xf, two);
                a.push_binary(OpKind::Sub, three, prod)
            };
            let shade = a.push_unary(OpKind::Sin, expr);
            let root = a.push_binary(OpKind::Add, shade, y);
            let (_ordinary, baked, _) = Domain {
                extent: [16, 16],
                varies: &|_| true,
                filtered: &|_| false,
            }
            .options(&a, root, Coordinates::Bake);
            baked.get(&shade).map(|b| b.samples())
        };
        assert_eq!(check_1d(false), Some(16));
        assert_eq!(check_1d(true), Some(16));

        // 2D radial disk guard (same shape as `strict_disk_boundary_and_negative_origin`),
        // verifying `sin(y_cell - x_cell * 2)` gets the identical baked table offer
        // whether spelled as `Sub(y, Mul(x, 2))` or `NegMulAdd(x, 2, y)`.
        let check_2d = |fused: bool| {
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let y = a.push_var(1);
            let xf = a.push_unary(OpKind::Floor, x);
            let yf = a.push_unary(OpKind::Floor, y);
            let one = a.push_const(1.0);
            let two = a.push_const(2.0);
            let five = a.push_const(5.0);
            let zero = a.push_const(0.0);
            let xs = a.push_binary(OpKind::Mul, xf, one);
            let ys = a.push_binary(OpKind::Mul, yf, one);
            let xs2 = a.push_binary(OpKind::Mul, xs, xs);
            let ys2 = a.push_binary(OpKind::Mul, ys, ys);
            let r2 = a.push_binary(OpKind::Add, xs2, ys2);
            let d = a.push_unary(OpKind::Sqrt, r2);
            let d_div = a.push_binary(OpKind::Div, d, one);
            let rad = a.push_binary(OpKind::Sub, five, d_div);
            let mask = a.push_binary(OpKind::Gt, rad, zero);
            let expr = if fused {
                a.push_ternary(OpKind::NegMulAdd, xf, two, yf)
            } else {
                let prod = a.push_binary(OpKind::Mul, xf, two);
                a.push_binary(OpKind::Sub, yf, prod)
            };
            let shade = a.push_unary(OpKind::Sin, expr);
            let field = a.push_ternary(OpKind::If, mask, shade, zero);

            let (_ordinary, baked, _) = Domain {
                extent: [16, 16],
                varies: &|_| true,
                filtered: &|_| false,
            }
            .options(&a, field, Coordinates::Bake);
            baked.get(&shade).map(|b| b.samples())
        };
        assert_eq!(check_2d(false), Some(69));
        assert_eq!(check_2d(true), Some(69));
    }

    #[test]
    fn abs_diff_is_total_arithmetic_and_a_magnitude_comparison_is_not() {
        // `Sin(AbsDiff(floor(x), 3.0))` against the unfused
        // `Sin(Abs(floor(x) - 3.0))`: one meaning, so one baked table offer.
        let offer = |fused: bool| {
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let y = a.push_var(1);
            let xf = a.push_unary(OpKind::Floor, x);
            let three = a.push_const(3.0);
            let expr = if fused {
                a.push_binary(OpKind::AbsDiff, xf, three)
            } else {
                let difference = a.push_binary(OpKind::Sub, xf, three);
                a.push_unary(OpKind::Abs, difference)
            };
            assert!(total_arithmetic(a.at(expr)));
            let shade = a.push_unary(OpKind::Sin, expr);
            let root = a.push_binary(OpKind::Add, shade, y);
            let (_ordinary, baked, _) = Domain {
                extent: [16, 16],
                varies: &|_| true,
                filtered: &|_| false,
            }
            .options(&a, root, Coordinates::Bake);
            baked.get(&shade).map(|b| b.samples())
        };
        assert_eq!(offer(false), Some(16));
        assert_eq!(offer(true), offer(false));

        // A comparison answers a mask, which is not arithmetic, and comparing
        // magnitudes does not make it so: the fused op is refused as the
        // comparison it means is.
        for (fused, plain) in [
            (OpKind::AbsLt, OpKind::Lt),
            (OpKind::AbsLe, OpKind::Le),
            (OpKind::AbsGt, OpKind::Gt),
            (OpKind::AbsGe, OpKind::Ge),
        ] {
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let y = a.push_var(1);
            let one = a.push_binary(fused, x, y);
            let [ax, ay] = [x, y].map(|v| a.push_unary(OpKind::Abs, v));
            let spelled = a.push_binary(plain, ax, ay);
            assert!(!total_arithmetic(a.at(spelled)));
            assert_eq!(
                total_arithmetic(a.at(one)),
                total_arithmetic(a.at(spelled)),
                "{fused:?}"
            );
        }
    }
}
