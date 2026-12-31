//! Project a reduction onto its own integer lattice. Once a projection is
//! proved, the frame extractor chooses among the legal storage recipes.
//! The residual still combines the terms in the original order.
use super::cache_cost::Inputs;
use super::work::Work;
use crate::ir::LatticeShape;
use crate::ir::arena::{BufferDecl, BufferIdentity};
use crate::ir::{Bound, ExprArena, ExprData, ExprId, Fold, Kernel, OpKind, SideTable, Variance};
use crate::search::egraph::extract::storage::Edges;
use std::collections::{BTreeMap, BTreeSet};

/// Which storage domains the consumer can bind alongside static planes.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Domains {
    /// Only immutable spatial planes.
    Spatial,
    /// Also accepts an immutable snapshot of each demanded index table.
    WithIndices,
    /// Ordinal storage on a lattice whose origin is supplied at collapse.
    /// The producer's second axis inherits the consumer's sampling origin.
    LatticeIndices,
    /// Pixel inputs fixed for a particular page. The binder must give
    /// every spatial producer the corresponding coordinate snapshot.
    Paged([crate::ir::arena::UniformIdentity; 3]),
}

impl Domains {
    pub(crate) fn scheduled(self, id: crate::ir::arena::UniformIdentity) -> bool {
        matches!(self, Self::Paged(slots) if slots.contains(&id))
    }
}

pub(crate) struct Projection {
    pub(crate) residual: Kernel,
    pub(crate) producers: Vec<(BufferDecl, Kernel)>,
    pub(crate) persistent: Option<super::Persistent>,
}

impl Projection {
    /// Cost the emitted residual including actual loop multiplicities, then
    /// charge each independent producer on its own projected domain.
    pub(crate) fn price(
        &self,
        prices: super::FramePrices<'_>,
        physical_read: impl Fn(crate::ir::Term<'_>) -> u64,
    ) -> (u128, i128) {
        let shape = LatticeShape::new(prices.extent);
        let model = prices.model;
        let mut correction = 0i128;
        let mut charge = |k: &Kernel, shape| {
            let mut arena = ExprArena::new();
            let root = arena.splice_term(k.term());
            let work = Work::new(&arena, shape, &model.costs);
            let wires = Edges::new(&arena, model);
            for n in arena.at(root).descendants() {
                correction = correction
                    .checked_add(wires.on(shape, n))
                    .expect("index wire cost overflow");
            }
            work.total(arena.at(root))
        };
        let mut inputs = Inputs::default();
        let residual = charge(&self.residual, shape);
        let visits = u128::from(shape.evals(self.residual.root().variance()));
        // Replace the abstract gather exactly once. The original ordinal
        // lookup is a broadcast. A pixel-dependent address must pay for
        // lowering, bounds, and the physical load at each consumer visit.
        inputs.residual = residual;
        let mut spatial = 0u128;
        for n in self
            .residual
            .root()
            .descendants()
            .filter(|n| n.kind() == OpKind::Gather)
        {
            let &[buf, _, pixel] = &*n.kids() else {
                continue;
            };
            let ExprData::Buffer(id) = *buf else { continue };
            let decl = self.residual.buffers()[id.0 as usize];
            if !self.producers.iter().any(|(input, _)| input.id == decl.id) {
                continue;
            }
            let reads = u128::from(decl.width) * visits;
            let abstract_cost = reads
                .checked_mul(model.costs.cost(OpKind::Gather) as u128)
                .expect("index read cost overflow");
            inputs.residual = inputs
                .residual
                .checked_sub(abstract_cost)
                .expect("gather absent from loop cost");
            if matches!(*pixel, ExprData::Const(_)) {
                inputs.read += abstract_cost;
                continue;
            }
            let unit = physical_read(self.residual.term().at(n));
            spatial = reads
                .checked_mul(u128::from(unit))
                .and_then(|cost| spatial.checked_add(cost))
                .expect("pixel-index read cost overflow");
        }
        let mut stored = BTreeSet::new();
        for &(decl, ref body) in &self.producers {
            let trips = u128::from(decl.width);
            if !stored.insert(decl.id) {
                continue;
            }
            let cells = trips * u128::from(decl.height);
            inputs.planes += 1;
            inputs.stores += cells;
            inputs.bytes += cells * size_of::<f32>() as u128;
            inputs.producer = inputs
                .producer
                .checked_add(charge(body, LatticeShape::new([decl.width, decl.height])))
                .expect("producer cost overflow");
        }
        let price = model
            .materialization_cost(inputs)
            .checked_add(spatial)
            .expect("projection price overflow");
        (price, correction)
    }
}

/// Give all competing schedules the same trip counts. Only close bound
/// edges here. Other argument uses keep their own provenance for the
/// spatial candidate and call analyses.
pub(super) fn close_bounds(
    a: &mut ExprArena,
    roots: &mut [ExprId],
    varies: impl Fn(&crate::ir::arena::UniformDecl) -> bool,
) {
    if !a
        .dag()
        .iter()
        .any(|n| matches!(*n, ExprData::Reduce(h) if h.known_range().is_none()))
    {
        return;
    }
    crate::ir::passes::rebuild_many(a, roots, |a, data, kids| {
        let ExprData::Reduce(header) = *data else {
            return None;
        };
        header.known_range().is_none().then(|| {
            let (lo, hi) = header.attach(kids[1..].iter().copied());
            let mut fixed = |id| {
                if let ExprData::Uniform(u) = *a.at(id) {
                    let decl = a.uniform_decl(u);
                    if let Some(x) = decl.default
                        && !varies(decl)
                    {
                        return a.push_const(x);
                    }
                }
                id
            };
            let bounds = [lo, hi].map(|b| b.map(&mut fixed));
            a.push_reduce(header.fold(), bounds[0], bounds[1], kids[0])
        })
    });
}

// Number the visited terms, not the ambient integer interval. Both
// products and sums are exact: 0 <= j*stride <= lo+j*stride < hi <= 2^24.
// The gather consumes j directly, so even odd strides need no division.
fn ordinal(a: &mut ExprArena, root: ExprId) -> Option<ExprId> {
    let ExprData::Reduce(header) = *a.at(root) else {
        panic!("ordinal projection requires a reduction");
    };
    let range = header
        .known_range()
        .expect("ordinal projection requires fixed bounds");
    let fold = header.fold();
    let axis = fold.binder();
    let body = a.at(root).kids()[0];
    if body
        .descendants()
        .any(|n| matches!(n.get(), ExprData::Reduce(h) if h.fold().binder() == axis))
    {
        return None;
    }
    if range.range().start == 0 && range.stride() == 1 {
        return Some(root);
    }
    let body = a.id_of(body);
    let j = a.push_var(axis.var());
    let stride = a.push_const(range.stride() as f32);
    let offset = a.push_const(range.range().start as f32);
    let distance = a.push_binary(OpKind::Mul, j, stride);
    let i = a.push_binary(OpKind::Add, offset, distance);
    let mapped = a.substitute_vars_with(body, &[(axis.var(), i)]);
    Some(a.push_reduce(
        Fold::new(fold.monoid(), axis),
        Bound::Lit(0),
        Bound::Lit(range.len()),
        mapped,
    ))
}

/// A finite ordinal and the frame coordinates in its lexical scope.
struct Domain {
    sampling: Domains,
    index: u8,
    count: u32,
    extent: [u32; 2],
}

impl Domain {
    // Every index offer has one ordinal. The second buffer dimension can
    // encode a single additional axis. Reject an incomplete address proof.
    fn grid(&self, support: Variance) -> Option<Grid> {
        let axis = match support.without(Variance::from_var(self.index)) {
            Variance::CONST => None,
            Variance::X => Some(0),
            Variance::Y => Some(1),
            _ => return None,
        };
        let cells = support.cardinality(|a| match a {
            a if a == self.index => Some(u64::from(self.count)),
            _ => self.extent.get(usize::from(a)).copied().map(u64::from),
        })?;
        if cells > u128::from(Fold::EXACT_BOUND) {
            return None;
        }
        let height = axis.map_or(1, |a| self.extent[usize::from(a)]);
        Some(Grid { axis, height })
    }
}

#[derive(Clone, Copy)]
struct Grid {
    axis: Option<u8>,
    height: u32,
}

impl Grid {
    // At least two ordinal values and at most 2^24 cells imply at most
    // 2^23 pixel centers. Every half-integer therefore round-trips exactly.
    fn producer(
        self,
        source: crate::ir::Term<'_>,
        domain: &Domain,
        proof: &mut ExprArena,
    ) -> (Kernel, ExprId) {
        let index = domain.index;
        let mut p = ExprArena::new();
        let root = p.splice_term(source);
        let x = p.push_var(0);
        let mut bind = vec![(index, x)];
        let mut undo = vec![(x, proof.push_var(index))];
        if let Some(axis) = self.axis {
            let y = p.push_var(1);
            let center = match domain.sampling {
                Domains::LatticeIndices => y,
                _ => {
                    let half = p.push_const(0.5);
                    p.push_binary(OpKind::Add, y, half)
                }
            };
            bind.push((axis, center));
            undo.push((center, proof.push_var(axis)));
        }
        let root = p.substitute_vars_with(root, &bind);
        assert!(p.free_index(root).is_none(), "open index producer");
        let original = proof.splice_replacing(&p, root, &undo);
        (Kernel::from_parts(p, root), original)
    }
}

impl Domains {
    pub(super) fn offers(
        self,
        a: &ExprArena,
        scopes: &SideTable<Variance>,
        frame: &super::coordinates::Domain<'_>,
    ) -> BTreeMap<(ExprId, usize), Projection> {
        let mut choices = BTreeMap::new();
        if self == Domains::Spatial {
            return choices;
        }
        let mut shared = BTreeMap::new();
        let audit = std::env::var_os("PF_PATH_AUDIT").is_some();
        let differentiated = super::differentiated(a.dag());
        for node in a.dag().iter() {
            let ExprData::Reduce(header) = *node else {
                continue;
            };
            let Some(range) = header.known_range() else {
                continue;
            };
            // The identity address i must be exact in an f32 gather.
            if !(2..=crate::ir::Fold::EXACT_BOUND).contains(&range.len())
                || differentiated[node]
                || node.free_index().is_some()
                || !matches!(scopes[node], Variance::COORDS | Variance::X | Variance::Y)
            {
                continue;
            }
            // Fold only portable constants. For example a statically disabled
            // spatial arm must not taint the live index with pixel variance.
            let site = a.id_of(node);
            let mut source = ExprArena::new();
            let raw = source.splice(a, site);
            let Some(raw) = ordinal(&mut source, raw) else {
                continue;
            };
            // Apply the caller's fixed captures before computing support.
            let raw = crate::ir::passes::rebuild_arena(&mut source, raw, |a, data, _| {
                let ExprData::Uniform(u) = *data else {
                    return None;
                };
                let decl = a.uniform_decl(u);
                let value = decl.default?;
                (!(frame.varies)(decl)).then(|| a.push_const(value))
            });
            let normalized =
                crate::search::math::algebra::ConstantFold::specialize(&mut source, raw);
            let normalized =
                crate::ir::passes::rebuild_arena(&mut source, normalized, |a, data, kids| {
                    let (ExprData::Op(OpKind::If), &[mask, yes, no]) = (data, kids) else {
                        return None;
                    };
                    if yes == no {
                        return Some(yes);
                    }
                    super::cofactor::constant(a, mask).map(|take| if take { yes } else { no })
                });
            let (source, id) = source.compact(normalized);
            let a = &source;
            let scopes = crate::ir::variance::table(a.dag());
            let node = a.at(id);
            if !matches!(scopes[node], Variance::COORDS | Variance::X | Variance::Y) {
                continue;
            }
            let body = node.kids()[0];
            let mut eligible = a.dag().side_table(false);
            for n in a.dag().iter() {
                eligible[n] = !matches!(
                    n.kind(),
                    OpKind::Reduce
                        | OpKind::Dwrt
                        | OpKind::RawGather
                        | OpKind::Buffer
                        | OpKind::Param
                ) && n.children().all(|c| eligible[c]);
            }
            let index = header.fold().binder().var();
            let count = u32::try_from(range.len()).expect("index domain exceeds u32");
            let domain = Domain {
                sampling: self,
                index,
                count,
                extent: frame.extent,
            };
            let mut seen_cuts = BTreeSet::new();
            // Keep the ordinal-only option when a larger table would
            // bury a valuable shared subexpression. Include both strips
            // together as well as each on its own.
            let supports = match scopes[node] {
                Variance::COORDS => &crate::ir::operations::ROWS[..],
                _ => &[Variance::CONST][..],
            };
            for (choice, &allowed) in supports.iter().enumerate() {
                let mut pending = vec![body];
                let mut visited = BTreeSet::new();
                let mut cuts = Vec::new();
                while let Some(n) = pending.pop() {
                    let id = a.id_of(n);
                    if !visited.insert(id) || !scopes[n].depends_on(index) {
                        continue;
                    }
                    if matches!(n.kind(), OpKind::Reduce | OpKind::Dwrt) {
                        continue;
                    }
                    if eligible[n]
                        && scopes[n]
                            .intersection(Variance::COORDS)
                            .without(allowed)
                            .is_const()
                        && !n.kind().is_bitwise_domain()
                        && matches!(n.get(), ExprData::Op(_))
                        && let Some(grid) = domain.grid(scopes[n])
                    {
                        cuts.push((id, grid));
                    } else {
                        pending.extend(n.children());
                    }
                }
                if cuts.is_empty()
                    || !seen_cuts.insert(cuts.iter().map(|(id, _)| *id).collect::<Vec<_>>())
                {
                    continue;
                }
                let mut local = ExprArena::new();
                let mut edits = Vec::new();
                let mut producers = Vec::new();
                let mut proof = ExprArena::new();
                let mut inverse = Vec::new();
                for (id, grid) in cuts {
                    let (candidate, original) = grid.producer(a.term(id), &domain, &mut proof);
                    let (decl, producer) = shared
                        .entry((candidate.term().key(), count, grid.height))
                        .or_insert_with(|| {
                            (
                                BufferDecl {
                                    id: BufferIdentity::mint(),
                                    width: count,
                                    height: grid.height,
                                },
                                candidate.clone(),
                            )
                        });
                    assert_eq!(
                        producer.term().canonical(),
                        candidate.term().canonical(),
                        "index producer key collision"
                    );
                    let buffer = local.declare_buffer(*decl);
                    let i = local.push_var(index);
                    let pixel = match grid.axis {
                        Some(axis) => local.push_var(axis),
                        None => local.push_const(0.),
                    };
                    let read = local.push_gather(buffer, i, pixel);
                    edits.push((id, read));
                    inverse.push((read, original));
                    producers.push((*decl, producer.clone()));
                }
                if audit {
                    eprintln!("INDEX_OFFER {count} {}", edits.len());
                }
                let root = local.splice_replacing(a, id, &edits);
                assert_eq!(
                    proof.splice_replacing(&local, root, &inverse),
                    proof.splice(a, id),
                    "index projection did not restore its expression and binder"
                );
                choices.insert(
                    (site, choice),
                    Projection {
                        residual: Kernel::from_parts(local, root),
                        producers,
                        persistent: None,
                    },
                );
            }
        }
        choices
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Monoid, Uniform};
    use crate::search::egraph::decision::SearchModel;

    #[test]
    fn empty_and_open_domains_have_no_storage_recipe() {
        let count = Uniform::new(8.);
        let field = |end: Kernel| {
            Kernel::over_values(Monoid::SUM, &Kernel::constant(3.), &end, |i| {
                Kernel::x().add(i).sin().mul(&Kernel::y().sub(i).sin())
            })
        };
        let frame = super::super::coordinates::Domain {
            extent: [32, 64],
            varies: &|_| true,
            filtered: &|_| false,
        };
        for end in [Kernel::constant(3.), count.kernel()] {
            let mut a = ExprArena::new();
            let _ = a.splice_term(field(end).term());
            let scopes = crate::ir::variance::table(a.dag());
            assert!(Domains::WithIndices.offers(&a, &scopes, &frame).is_empty());
        }
    }

    #[test]
    fn reject_inexact_addresses_and_unbound_dimensions() {
        let slot = crate::ir::Binder::from_slot(0).unwrap().var();
        let domain = Domain {
            sampling: Domains::WithIndices,
            index: slot,
            count: 2,
            extent: [1 << 23, (1 << 23) + 1],
        };
        let i = Variance::from_var(slot);
        assert_eq!(domain.grid(i.union(Variance::X)).unwrap().height, 1 << 23);
        assert!(domain.grid(i.union(Variance::Y)).is_none());
        assert!(domain.grid(i.union(Variance::COORDS)).is_none());
        assert!(domain.grid(i.union(Variance::from_var(slot + 1))).is_none());
    }

    #[test]
    fn never_substitute_through_a_shadowed_binder() {
        let binder = crate::ir::Binder::from_slot(0).unwrap();
        let mut a = ExprArena::new();
        let i = a.push_var(binder.var());
        let inner = a.push_reduce(
            Fold::new(Monoid::SUM, binder),
            Bound::Lit(0),
            Bound::Lit(7),
            i,
        );
        let both = a.push_binary(OpKind::Mul, inner, i);
        let outer = a.push_reduce(
            Fold::new(Monoid::SUM, binder),
            Bound::Lit(0),
            Bound::Lit(4),
            both,
        );
        assert!(ordinal(&mut a, outer).is_none());
    }

    #[test]
    fn read_prices_rank_lifts_without_reinstating_the_inline_fold() {
        use crate::search::egraph::decision::Site;
        use crate::search::runtime::tiles::{FrameInput, FramePrices, Frontier};
        use std::sync::{Arc, Mutex};

        let t = Uniform::new(0.);
        let field = Kernel::min_over(8, |i| {
            let a = i.add(&t.kernel());
            let b = a.mul(&a).add(&a);
            let dx = Kernel::x().sub(&b.mul(&b));
            dx.mul(&dx).add(&Kernel::y())
        })
        .add(&Kernel::x());
        let select = |model: &SearchModel| {
            let placement = Frontier::frame(
                FrameInput {
                    field: &field,
                    params: &[t],
                    collect: None,
                    exact_enabled: true,
                    domains: Domains::WithIndices,
                    varies: &|_| true,
                },
                FramePrices {
                    extent: [64, 32],
                    frames: core::num::NonZeroU32::MIN,
                    model,
                },
                |_, _| panic!("unexpected spatial plane"),
            )
            .unwrap();
            (placement.indices.len(), placement.rank)
        };
        let mut ranks = Vec::new();
        for read in [1, 1_000_000] {
            let model = SearchModel::default()
                .reweighted([(("calls.materialize", "read"), read)])
                .unwrap();
            let plain = select(&model);
            assert_eq!(plain.0, 1);
            ranks.push(plain.1);
            let seen = Arc::new(Mutex::new([false; 2]));
            let hits = Arc::clone(&seen);
            let traced = model.observe(move |o| {
                let column = |name| o.columns.iter().position(|&c| c == name).unwrap();
                match o.site {
                    Site::Call("direct") if o.inputs[column("residual")] > 0 => {
                        let i = column("residual");
                        assert_eq!(o.score, o.inputs[i] * u128::from(o.weights[i]));
                        hits.lock().unwrap()[0] = true;
                    }
                    Site::Call("materialize") if o.inputs[column("stores")] == 8 => {
                        assert_eq!(o.weights[column("read")], read);
                        assert!(o.inputs[column("read")] > 0);
                        assert!(o.inputs[column("producer")] > 0);
                        hits.lock().unwrap()[1] = true;
                    }
                    _ => {}
                }
            });
            assert_eq!(select(&traced), plain);
            assert_eq!(*seen.lock().unwrap(), [true, true]);
        }
        assert!(ranks[0] < ranks[1]);
    }

    #[test]
    fn shared_bound_is_closed_in_the_direct_loop_and_every_use() {
        let n = Uniform::new(64.);
        let t = Uniform::new(0.);
        let field = Kernel::over_values(Monoid::MIN, &Kernel::constant(0.), &n.kernel(), |i| {
            Kernel::x().sub(&i.add(&t.kernel()).sin())
        });
        let mut a = ExprArena::new();
        let r = a.splice_term(field.term());
        let pair = a.push_binary(OpKind::Add, r, r);
        let mut roots = [pair, r, r];
        close_bounds(&mut a, &mut roots, |_| true);
        assert_eq!(roots, [pair, r, r]);
        close_bounds(&mut a, &mut roots, |u| u.id == t.identity());
        let [parent, left, right] = roots;
        assert_eq!(left, right);
        assert!(a.at(parent).children().all(|child| child == a.at(left)));
        assert_eq!(a.at(left).known_range().expect("closed bound").len(), 64);
        assert!(a.at(r).known_range().is_none());
    }
}
