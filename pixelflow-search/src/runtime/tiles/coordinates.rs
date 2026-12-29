//! A coordinate equivalence class is the pair of integer labels observed
//! by every path through a pure cut. All other inputs are frame scalars.
//!
//! For f(i)=floor(t+s*i), choose the endpoint with the smaller argument,
//! b=f(first). The read address f(i)-b is an integer in
//! [0,ceil(|s|*(N-1))], independently of the scalar translation t. This
//! upper bound can reserve one unused cell per axis in a given frame.
//! The producer recovers the original label as b+address. Neither t nor a
//! sampled hash is baked into the proof. Both programs retain their inputs.
use super::indices::Projection;
use pixelflow_ir::arena::{BufferDecl, BufferIdentity, UniformDecl};
use pixelflow_ir::{ExprArena, ExprData, ExprId, Kernel, Lit, Node, OpKind, SideTable};
use std::collections::BTreeMap;

mod bake;
pub use bake::{BakedCells, CellSpans, CellUpdate};
pub(crate) use bake::{BakedOffer, UpdateOffer};

#[derive(Clone, Copy)]
pub(super) enum Coordinates {
    Off,
    On,
    Persistent,
    Bake,
    Update,
}

const CENTER_LIMIT: u32 = 1 << 23;
const INDEX_LIMIT: u64 = 1 << 24;
type Cut = [Option<ExprId>; 2];

// Keep the exact signed ratio of the binary literals through the affine
// part. Unrepresentable ratios are ineligible, never rounded toward zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Rate(i64, i64);
impl Rate {
    const ONE: Self = Self(1, 1);
    fn ratio(mut n: i128, mut d: i128) -> Option<Self> {
        if d == 0 {
            return None;
        }
        if d < 0 {
            n = n.checked_neg()?;
            d = d.checked_neg()?;
        }
        let (mut a, mut b) = (n.checked_abs()?, d);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        Some(Self(i64::try_from(n / a).ok()?, i64::try_from(d / a).ok()?))
    }
    fn literal(x: f32) -> Option<Self> {
        if !x.is_finite() {
            return None;
        }
        if x == 0. {
            return Some(Self(0, 1));
        }
        let bits = x.to_bits();
        let exp = i32::try_from((bits >> 23) & 255).unwrap();
        if exp == 0 {
            return None;
        }
        let mantissa = i128::from((bits & 0x7fffff) | (1 << 23));
        let signed = if bits >> 31 == 0 { mantissa } else { -mantissa };
        let shift = exp - 127 - 23;
        if !(-86..=40).contains(&shift) {
            return None;
        }
        Self::ratio(signed << shift.max(0), 1 << (-shift).max(0))
    }
    fn product(self, b: Self) -> Option<Self> {
        Self::ratio(
            i128::from(self.0) * i128::from(b.0),
            i128::from(self.1) * i128::from(b.1),
        )
    }
    fn inverse(self) -> Option<Self> {
        Self::ratio(self.1.into(), self.0.into())
    }
    fn sum(self, b: Self) -> Option<Self> {
        let x = i128::from(self.0) * i128::from(b.1);
        let y = i128::from(b.0) * i128::from(self.1);
        Self::ratio(x.checked_add(y)?, i128::from(self.1) * i128::from(b.1))
    }
    fn cells(self, n: u32) -> Option<u32> {
        let speed = self.0.unsigned_abs();
        let den = self.1 as u64;
        if speed == 0 || speed > den || !(1..=CENTER_LIMIT).contains(&n) {
            return None;
        }
        let span = u128::from(speed) * u128::from(n - 1);
        Some(
            u32::try_from(span.div_ceil(u128::from(den)) + 1)
                .expect("cell count exceeds the extent"),
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fact {
    Unknown,
    Scalar(Option<Rate>),
    Affine(u8, Rate),
    Cells(Cut),
}
impl Fact {
    fn scale(self, b: Self) -> Self {
        match (self, b) {
            (Self::Scalar(x), Self::Scalar(y)) => {
                Self::Scalar(x.zip(y).and_then(|(a, b)| a.product(b)))
            }
            (Self::Affine(k, s), Self::Scalar(Some(a)))
            | (Self::Scalar(Some(a)), Self::Affine(k, s)) => {
                s.product(a).map_or(Self::Unknown, |r| Self::Affine(k, r))
            }
            _ => Self::Unknown,
        }
    }
    fn reciprocal(self) -> Self {
        match self {
            Self::Scalar(s) => Self::Scalar(s.and_then(Rate::inverse)),
            _ => Self::Unknown,
        }
    }
    fn plus(self, b: Self) -> Self {
        match (self, b) {
            (Self::Scalar(x), Self::Scalar(y)) => {
                Self::Scalar(x.zip(y).and_then(|(a, b)| a.sum(b)))
            }
            (Self::Affine(k, r), Self::Scalar(_)) | (Self::Scalar(_), Self::Affine(k, r)) => {
                Self::Affine(k, r)
            }
            (Self::Affine(k, r), Self::Affine(j, s)) if k == j => {
                r.sum(s).map_or(Self::Unknown, |x| Self::Affine(k, x))
            }
            _ => Self::Unknown,
        }
    }
    fn op(n: Node<'_, ExprData>, facts: &SideTable<Self>) -> Self {
        use OpKind::*;
        let is_primitive = |op: OpKind| {
            matches!(
                op,
                Add | Sub
                    | Mul
                    | Div
                    | Neg
                    | Abs
                    | Min
                    | Max
                    | Floor
                    | Ceil
                    | Round
                    | Recip
                    | Sqrt
                    | Rsqrt
                    | Sin
                    | Cos
                    | Tan
                    | Asin
                    | Acos
                    | Atan
                    | Atan2
                    | Exp
                    | Exp2
                    | Ln
                    | Log2
                    | Log10
                    | Pow
            )
        };
        let op = n.kind();
        if !is_primitive(op) && !op.meaning().is_some_and(|m| m.all_ops(is_primitive)) {
            return Self::Unknown;
        }
        let mut joined = [None; 2];
        let mut affine = false;
        for child in n.children() {
            match facts[child] {
                Self::Unknown => return Self::Unknown,
                Self::Affine(..) => affine = true,
                Self::Scalar(_) => {}
                Self::Cells(labels) => {
                    for (old, source) in joined.iter_mut().zip(labels) {
                        if let Some(id) = source
                            && old.replace(id).is_some_and(|prior| prior != id)
                        {
                            return Self::Unknown;
                        }
                    }
                }
            }
        }
        if joined != [None; 2] {
            return if affine {
                Self::Unknown
            } else {
                Self::Cells(joined)
            };
        }
        let k = n.kids();
        let arg = |i: usize| facts[k[i]];
        let minus = Self::Scalar(Some(Rate(-1, 1)));
        let apply_primitive = |prim: OpKind, l: Self, r: Self| match prim {
            Add => Some(l.plus(r)),
            Sub => Some(l.plus(r.scale(minus))),
            Mul => Some(l.scale(r)),
            Div => Some(l.scale(r.reciprocal())),
            _ => None,
        };
        if let Some(meaning) = op.meaning() {
            return meaning
                .eval(
                    |i| Some(arg(i)),
                    // A nonlinear primitive of a scalar is a scalar of no
                    // known rate, as the fallback below says of the op itself.
                    |_, v| matches!(v, Self::Scalar(_)).then_some(Self::Scalar(None)),
                    apply_primitive,
                )
                .unwrap_or(Self::Unknown);
        }
        match op {
            Add | Sub | Mul | Div => apply_primitive(op, arg(0), arg(1)).unwrap_or(Self::Unknown),
            Neg => arg(0).scale(minus),
            Recip => arg(0).reciprocal(),
            _ if !affine => Self::Scalar(None),
            _ => Self::Unknown,
        }
    }
}

#[derive(Clone, Copy)]
struct Axis {
    cells: u32,
    first: f32,
}
struct Site {
    id: ExprId,
    labels: Cut,
    shape: [u32; 2],
}

/// A pure cell function independent of the caller's coordinate map.
/// A table at (i, j) stores body(origins[0] + i, origins[1] + j).
#[derive(Clone)]
pub struct Persistent {
    /// Evaluate on absolute signed integer labels. Reuse requires the same
    /// labels and the same values for all of this kernel's live captures.
    pub body: Kernel,
    /// Scalar integer minima for this caller, zero on an unused axis.
    pub origins: [Kernel; 2],
}

struct Programs {
    table: Kernel,
    read: ExprArena,
    addresses: [ExprId; 2],
    persistent: Persistent,
}

/// The grid and fixed declarations for which the label bound is proved.
/// Both endpoints and the producer must use this same specialization.
pub(super) struct Domain<'a> {
    pub extent: [u32; 2],
    pub varies: &'a dyn Fn(&UniformDecl) -> bool,
    /// Sites where the frame extractor can substitute an interpolated read.
    pub filtered: &'a dyn Fn(ExprId) -> bool,
}

/// Readers of the linked frame and their exposure to a filtered substitution.
/// We prove compatibility with every eligible combination before pricing.
struct Readers {
    root: ExprId,
    interpolated: SideTable<bool>,
}

impl Domain<'_> {
    fn discover(&self, a: &ExprArena, frame: &mut Readers) -> (Vec<Site>, BTreeMap<ExprId, Axis>) {
        let Self {
            extent,
            varies,
            filtered,
        } = *self;
        let root = frame.root;
        let mut facts = a.dag().side_table(Fact::Unknown);
        let mut live = a.dag().side_table(false);
        let mut readers = a.dag().side_table(0usize);
        let mut edge = a.dag().side_table(false);
        edge[a.at(root)] = true;
        for n in a.at(root).descendants() {
            live[n] = true;
        }
        let mut axes = BTreeMap::new();
        let mut folds = 0usize;
        let mut rejected = 0usize;
        let mut overflow = 0usize;
        let mut interpolated_labels = 0usize;
        for n in a.dag().iter().filter(|&n| live[n]) {
            folds += usize::from(n.kind() == OpKind::Floor);
            frame.interpolated[n] =
                filtered(a.id_of(n)) || n.children().any(|c| frame.interpolated[c]);
            facts[n] = match *n {
                ExprData::Uniform(u) => {
                    let d = a.uniform_decl(u);
                    Fact::Scalar(if varies(d) {
                        None
                    } else {
                        d.default.and_then(Rate::literal)
                    })
                }
                ExprData::Const(Lit::Real(x)) => Fact::Scalar(Rate::literal(x)),
                ExprData::Var(k @ 0..=1) => Fact::Affine(k, Rate::ONE),
                // Lowering reapplies selected cuts inside lookup addresses.
                // Interpolating a floor can give a fractional label. Interpolating
                // its input can change the affine span or the endpoint origin.
                ExprData::Op(OpKind::Floor) if frame.interpolated[n] => {
                    interpolated_labels += 1;
                    Fact::Unknown
                }
                ExprData::Op(OpKind::Floor) if let Fact::Affine(k, s) = facts[n.kids()[0]] => {
                    let i = usize::from(k);
                    let width = extent[i];
                    if let Some(cells) = s.cells(width) {
                        let id = a.id_of(n);
                        let first = if s.0 > 0 { 0.5 } else { width as f32 - 0.5 };
                        axes.insert(id, Axis { cells, first });
                        let mut label = [None; 2];
                        label[i] = Some(id);
                        Fact::Cells(label)
                    } else {
                        rejected += 1;
                        Fact::Unknown
                    }
                }
                ExprData::Op(_) => Fact::op(n, &facts),
                _ => Fact::Unknown,
            };
            for child in n.children() {
                readers[child] += 1;
                edge[child] |= facts[child] != facts[n];
            }
        }
        let mut sites = vec![];
        for n in a.dag().iter() {
            let Fact::Cells(labels) = facts[n] else {
                continue;
            };
            let id = a.id_of(n);
            // A bare label is already required to address the table. At other
            // sites expose both shared dependencies and the outgoing boundary.
            if axes.contains_key(&id) || (!edge[n] && readers[n] < 2) {
                continue;
            }
            let shape = labels.map(|label| label.map_or(1, |k| axes[&k].cells));
            if u64::from(shape[0]) * u64::from(shape[1]) <= INDEX_LIMIT {
                sites.push(Site { id, labels, shape });
            } else {
                overflow += 1;
            }
        }
        if std::env::var_os("PF_COORDINATE_TRACE").is_some() {
            eprintln!(
                "COORDINATE_CUT floors={folds} axes={} unsupported={} sparse_or_oversize={rejected} table_overflow={overflow} offers={} bounds=ceil_span_plus_one interpolated_labels={interpolated_labels}",
                axes.len(),
                folds - axes.len() - rejected,
                sites.len()
            );
        }
        (sites, axes)
    }

    // Construct the gather and its inverse together. Specializing the *whole*
    // floor operand at the endpoint preserves scaled warps and all captures.
    fn programs(&self, a: &ExprArena, site: &Site, axes: &BTreeMap<ExprId, Axis>) -> Programs {
        let mut read = ExprArena::new();
        let mut body = ExprArena::new();
        let mut grid = ExprArena::new();
        let mut check = ExprArena::new();
        let mut addresses = [read.push_const(0.); 2];
        let mut origins = addresses;
        let mut labels = vec![];
        let mut local = vec![];
        let mut inverse = vec![];
        for (axis, &cut) in site.labels.iter().enumerate() {
            let Some(cut) = cut else { continue };
            let k = u8::try_from(axis).unwrap();
            let cell = read.splice(a, cut);
            let first = read.push_const(axes[&cut].first);
            let low = read.substitute_vars_with(cell, &[(k, first)]);
            assert!(
                !read.at(low).has_var(),
                "unaccounted coordinate at a cell origin"
            );
            addresses[axis] = read.push_binary(OpKind::Sub, cell, low);
            origins[axis] = low;
            let label = body.push_var(k);
            labels.push((cut, label));
            inverse.push((label, check.splice(a, cut)));
            let origin = grid.splice(&read, low);
            let index = grid.push_var(k);
            let recovered = grid.push_binary(OpKind::Add, origin, index);
            local.push((label, recovered));
        }
        // H(Lx, Ly) must reproduce the open source, including every capture.
        // Constructing H in its own arena excludes even unused warp arguments.
        let h = body.splice_replacing(a, site.id, &labels);
        assert_eq!(
            check.splice_replacing(&body, h, &inverse),
            check.splice(a, site.id),
            "cell substitution lost a varying input"
        );
        // The ordinary table and persistent reads use the same H. Relabeling
        // local indices by the two origins inverts the gather subtraction.
        let table = grid.splice_replacing(&body, h, &local);
        for ((label, _), &(expected, recovered)) in inverse.iter_mut().zip(&local) {
            assert_eq!(*label, expected, "incorrect coordinate axis");
            *label = recovered;
        }
        assert_eq!(
            check.splice_replacing(&grid, table, &inverse),
            check.splice(a, site.id),
            "rebased cell producer changed the expression"
        );
        let origins = origins.map(|low| {
            let mut scalar = ExprArena::new();
            let root = scalar.splice(&read, low);
            self.close(scalar, root)
        });
        Programs {
            table: self.close(grid, table),
            read,
            addresses,
            persistent: Persistent {
                body: self.close(body, h),
                origins,
            },
        }
    }

    fn close(&self, mut body: ExprArena, table: ExprId) -> Kernel {
        let varies = self.varies;
        assert!(
            body.buffers().is_empty(),
            "coordinate producer reads storage"
        );
        assert!(body.free_index(table).is_none(), "open coordinate producer");
        // Close only declared constants, after proving the open expression.
        // Splicing the live fragment drops now unused argument declarations.
        if body
            .uniforms()
            .iter()
            .any(|u| u.default.is_some() && !varies(u))
        {
            let table = pixelflow_ir::passes::rebuild_arena(&mut body, table, |a, data, _| {
                let ExprData::Uniform(u) = *data else {
                    return None;
                };
                let d = *a.uniform_decl(u);
                let value = d.default?;
                (!varies(&d)).then(|| a.push_const(value))
            });
            let mut closed = ExprArena::new();
            let id = closed.splice(&body, table);
            return Kernel::from_parts(closed, id);
        }
        Kernel::from_parts(body, table)
    }

    #[cfg(test)]
    fn offers(&self, a: &ExprArena, root: ExprId) -> BTreeMap<ExprId, Projection> {
        self.options(a, root, Coordinates::On).0
    }
    pub(super) fn options(
        &self,
        a: &ExprArena,
        root: ExprId,
        mode: Coordinates,
    ) -> (
        BTreeMap<ExprId, Projection>,
        BTreeMap<ExprId, BakedOffer>,
        Vec<UpdateOffer>,
    ) {
        assert!(!self.extent.contains(&0), "empty frame extent");
        let mut frame = Readers {
            root,
            interpolated: a.dag().side_table(false),
        };
        let (sites, axes) = self.discover(a, &mut frame);
        let mut shared = BTreeMap::new();
        let mut output = BTreeMap::new();
        for site in &sites {
            let Programs {
                table,
                mut read,
                addresses: [x, y],
                persistent,
            } = self.programs(a, site, &axes);
            let (decl, producer) = shared
                .entry((table.term().key(), site.shape))
                .or_insert_with(|| {
                    let [width, height] = site.shape;
                    (
                        BufferDecl {
                            id: BufferIdentity::mint(),
                            width,
                            height,
                        },
                        table.clone(),
                    )
                });
            assert_eq!(
                producer.term().canonical(),
                table.term().canonical(),
                "coordinate producer key collision"
            );
            let input = read.declare_buffer(*decl);
            let r = read.push_gather(input, x, y);
            let projection = Projection {
                residual: Kernel::from_parts(read, r),
                producers: vec![(*decl, producer.clone())],
                persistent: Some(persistent),
            };
            assert!(
                output.insert(site.id, projection).is_none(),
                "duplicate coordinate offer"
            );
        }
        let (captures, updates) =
            if matches!(mode, Coordinates::Bake | Coordinates::Update) && !sites.is_empty() {
                bake::CellField {
                    domain: self,
                    arena: a,
                    sites: &sites,
                    cells: &output,
                }
                .offers(&frame, mode)
            } else {
                Default::default()
            };
        (output, captures, updates)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_ir::Uniform;

    fn lookup(field: &Kernel, extent: [u32; 2]) -> Option<Projection> {
        let mut a = ExprArena::new();
        let r = a.splice_term(field.term());
        Domain {
            extent,
            varies: &|_| true,
            filtered: &|_| false,
        }
        .offers(&a, r)
        .remove(&r)
    }

    #[test]
    fn rime_cell_fields_keep_the_expr_and_warp_inputs() {
        let k = Kernel::constant;
        let kick = Uniform::new(1.5);
        let bob = Uniform::new(-3.);
        let x = Kernel::x().sub(&kick.kernel()).sub(&k(738.));
        let y = Kernel::y().sub(&k(235.)).add(&bob.kernel());
        for (div, mul, shape) in [
            ([60., 60.], [7., 131.], [33, 48]),
            ([38., 30.], [11., 157.], [27, 19]),
            ([46., 46.], [3., 41.], [22, 13]),
        ] {
            let cx = Kernel::x().div(&k(div[0])).floor();
            let cy = Kernel::y().div(&k(div[1])).floor();
            let n = cx.mul(&k(mul[0])).add(&cy.mul(&k(mul[1])));
            let s = n.mul(&k(12.9898)).sin().mul(&k(43758.547));
            let hash = s.sub(&s.floor());
            let field = if div[0] == 60. {
                hash.at(x.mul(&k(2.)), y.sub(&k(172.)).mul(&k(5.2)))
            } else {
                hash.at(&x, &y)
            }
            .linked();
            let p = lookup(&field, [960, 540]).expect("missing scaled cell");
            let (decl, g) = &p.producers[0];
            assert_eq!([decl.width, decl.height], shape);
            let h = p.persistent.as_ref().expect("missing hash decomposition");
            assert!(h.body.uniforms().is_empty());
            assert_eq!(h.origins[0].uniforms(), &[kick.decl()]);
            assert_eq!(h.origins[1].uniforms(), &[bob.decl()]);
            let unwarped = lookup(&hash, [960, 540]).unwrap().persistent.unwrap();
            assert_eq!(h.body.term().canonical(), unwarped.body.term().canonical());
            for leaf in [g, &p.residual] {
                assert!(leaf.uniforms().contains(&kick.decl()));
                assert!(leaf.uniforms().contains(&bob.decl()));
            }
            assert!(g.root().descendants().any(|n| n.kind() == OpKind::Sin));
            let mut a = ExprArena::new();
            let id = a.splice_term(field.term());
            let fixed = Domain {
                extent: [960, 540],
                varies: &|_| false,
                filtered: &|_| false,
            }
            .offers(&a, id);
            assert!(fixed[&id].producers[0].1.uniforms().is_empty());
            let h = fixed[&id].persistent.as_ref().unwrap();
            assert!(h.origins.iter().all(|o| o.uniforms().is_empty()));
        }
    }

    #[test]
    fn separate_body_captures_from_the_moving_window() {
        let offset = Uniform::new(-21.);
        let phase = Uniform::new(0.25);
        let col = Kernel::x().add(&offset.kernel()).floor();
        let field = col.add(&phase.kernel()).sin();
        let p = lookup(&field, [48, 32]).unwrap();
        let h = p.persistent.unwrap();
        assert_eq!(h.body.uniforms(), &[phase.decl()]);
        assert_eq!(h.origins[0].uniforms(), &[offset.decl()]);
        assert_eq!(
            h.origins[1].term().canonical(),
            Kernel::constant(0.).term().canonical()
        );
        let local = h.origins[0].add(&Kernel::x());
        let table = h.body.at(local, Kernel::y()).linked();
        assert_eq!(
            table.term().canonical(),
            p.producers[0].1.term().canonical()
        );
        let restored = h.body.at(&col, Kernel::y()).linked();
        assert_eq!(restored.term().canonical(), field.term().canonical());
    }

    #[test]
    fn reverse_axis_and_shared_reader() {
        let k = Kernel::constant;
        let col = k(45.).sub(&Kernel::x()).div(&k(7.)).floor();
        let h = col.sin();
        let mut a = ExprArena::new();
        let id = a.splice_term(h.term());
        let field = h.mul(&Kernel::x()).add(&h.mul(&Kernel::y()));
        let root = a.splice_term(field.term());
        let choices = Domain {
            extent: [960, 540],
            varies: &|_| true,
            filtered: &|_| false,
        }
        .offers(&a, root);
        assert_eq!(choices.len(), 1);
        let (decl, _) = &choices[&id].producers[0];
        assert_eq!([decl.width, decl.height], [138, 1]);
        let read = choices[&id].residual.root();
        assert!(
            read.descendants()
                .any(|n| matches!(*n,ExprData::Const(Lit::Real(x)) if x==959.5))
        );
    }

    #[test]
    fn reject_missing_inputs_and_unsafe_shapes() {
        let k = Kernel::constant;
        let x = Kernel::x();
        let y = Kernel::y();
        let u = Uniform::new(0.25).kernel();
        let cx = x.div(&k(7.)).floor();
        for f in [
            cx.add(&x),
            cx.add(&y),
            cx.add(&x.div(&k(8.)).floor()),
            x.mul(&u).floor().sin(),
            x.add(&y).floor().sin(),
            x.mul(&k(2.)).floor().sin(),
        ] {
            assert!(lookup(&f, [64, 64]).is_none());
        }
        assert!(lookup(&cx.sin(), [CENTER_LIMIT + 1, 1]).is_none());
        assert!(lookup(&cx.add(&y.floor()), [CENTER_LIMIT, 64]).is_none());
    }
}
