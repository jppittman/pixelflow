//! Project a reduction onto its own integer lattice. This constructs an
//! alternative, never a second placement pass. The unmodified loop remains
//! in the frame graph and competes with every storage recipe.
use super::cache_cost::Inputs;
use super::work::Work;
use crate::egraph::decision::SearchModel;
use crate::egraph::extract::storage::Edges;
use pixelflow_ir::arena::{BufferDecl, BufferIdentity};
use pixelflow_ir::{
    Bound, ExprArena, ExprData, ExprId, Fold, Kernel, LatticeShape, OpKind, SideTable, Variance,
};
use std::collections::{BTreeMap, BTreeSet};

/// Which storage domains the consumer can bind alongside static planes.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Domains {
    /// Only immutable spatial planes.
    Spatial,
    /// Also accepts an immutable snapshot of each demanded index table.
    WithIndices,
    /// Pixel inputs fixed for a particular page. The binder must give
    /// every spatial producer the corresponding coordinate snapshot.
    Paged([pixelflow_ir::arena::UniformIdentity; 3]),
}

impl Domains {
    pub(crate) fn scheduled(self, id: pixelflow_ir::arena::UniformIdentity) -> bool {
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
    /// charge each independent producer on its own one-dimensional domain.
    pub(crate) fn price(&self, shape: LatticeShape, model: &SearchModel) -> (u128, i128) {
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
        for &(decl, ref body) in &self.producers {
            let rows = u128::from(decl.width);
            inputs.planes += 1;
            inputs.stores += rows;
            inputs.bytes += rows * size_of::<f32>() as u128;
            inputs.producer = inputs
                .producer
                .checked_add(charge(body, LatticeShape::new([decl.width, 1])))
                .expect("producer cost overflow");
            inputs.read = inputs
                .read
                .checked_add(rows * visits * model.costs.cost(OpKind::Gather) as u128)
                .expect("index read cost overflow");
        }
        // Work already includes each gather in the loop body.
        inputs.residual = residual
            .checked_sub(inputs.read)
            .expect("gather absent from loop cost");
        (model.materialization_cost(inputs), correction)
    }
}

/// Give all competing schedules the same trip counts. Only close bound
/// edges here. Other argument uses keep their own provenance for the
/// spatial candidate and call analyses.
pub(super) fn close_bounds(
    a: &mut ExprArena,
    roots: &mut [ExprId],
    varies: impl Fn(&pixelflow_ir::arena::UniformDecl) -> bool,
) {
    if !a
        .dag()
        .iter()
        .any(|n| matches!(*n, ExprData::Reduce(h) if h.known_range().is_none()))
    {
        return;
    }
    pixelflow_ir::passes::rebuild_many(a, roots, |a, data, kids| {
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
    if range.range().start == 0 && range.stride() == 1 {
        return Some(root);
    }
    let axis = fold.binder();
    let body = a.at(root).kids()[0];
    if body
        .descendants()
        .any(|n| matches!(n.get(), ExprData::Reduce(h) if h.fold().binder() == axis))
    {
        return None;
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

impl Domains {
    pub(crate) fn offers(
        self,
        a: &ExprArena,
        scopes: &SideTable<Variance>,
        varies: impl Fn(&pixelflow_ir::arena::UniformDecl) -> bool,
    ) -> BTreeMap<ExprId, Projection> {
        let mut choices = BTreeMap::new();
        if self == Domains::Spatial {
            return choices;
        }
        let mut shared = BTreeMap::new();
        let audit = std::env::var_os("PF_PATH_AUDIT").is_some();
        for node in a.dag().iter() {
            let ExprData::Reduce(header) = *node else {
                continue;
            };
            let Some(range) = header.known_range() else {
                continue;
            };
            // The identity address i must be exact in an f32 gather.
            if !(2..=pixelflow_ir::Fold::EXACT_BOUND).contains(&range.len())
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
            let raw = pixelflow_ir::passes::rebuild_arena(&mut source, raw, |a, data, _| {
                let ExprData::Uniform(u) = *data else {
                    return None;
                };
                let decl = a.uniform_decl(u);
                let value = decl.default?;
                (!varies(decl)).then(|| a.push_const(value))
            });
            let normalized = crate::math::algebra::ConstantFold::specialize(&mut source, raw);
            let normalized =
                pixelflow_ir::passes::rebuild_arena(&mut source, normalized, |a, data, kids| {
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
            let scopes = pixelflow_ir::variance::table(a.dag());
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
            let mut pending = vec![body];
            let mut visited = BTreeSet::new();
            let mut local = ExprArena::new();
            let mut edits = Vec::new();
            let mut producers = Vec::new();
            let mut proof = ExprArena::new();
            let mut inverse = Vec::new();
            while let Some(n) = pending.pop() {
                let id = a.id_of(n);
                if !visited.insert(id) || !scopes[n].depends_on(index) {
                    continue;
                }
                if matches!(n.kind(), OpKind::Reduce | OpKind::Dwrt) {
                    continue;
                }
                // Maximal real outputs of the index-only subgraph. Comparisons
                // and word operations stay in the consumer with their type.
                if !eligible[n]
                    || scopes[n] != Variance::from_var(index)
                    || n.kind().is_bitwise_domain()
                    || !matches!(n.get(), ExprData::Op(_))
                {
                    pending.extend(n.children());
                    continue;
                }
                let candidate = {
                    let mut p = ExprArena::new();
                    let root = p.splice(a, id);
                    let x = p.push_var(0);
                    let root = p.substitute_vars_with(root, &[(index, x)]);
                    assert!(p.free_index(root).is_none(), "open index producer");
                    Kernel::from_parts(p, root)
                };
                let (decl, producer) = shared
                    .entry((candidate.term().key(), count))
                    .or_insert_with(|| {
                        (
                            BufferDecl {
                                id: BufferIdentity::mint(),
                                width: count,
                                height: 1,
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
                let zero = local.push_const(0.);
                let read = local.push_gather(buffer, i, zero);
                edits.push((id, read));
                let src = proof.splice_term(producer.term());
                let original = proof.push_var(index);
                inverse.push((read, proof.substitute_vars_with(src, &[(0, original)])));
                producers.push((*decl, producer.clone()));
            }
            if audit && !edits.is_empty() {
                eprintln!("INDEX_OFFER {count} {}", edits.len());
            }
            if edits.is_empty() {
                continue;
            }
            let root = local.splice_replacing(a, id, &edits);
            assert_eq!(
                proof.splice_replacing(&local, root, &inverse),
                proof.splice(a, id),
                "index projection did not restore its expression and binder"
            );
            choices.insert(
                site,
                Projection {
                    residual: Kernel::from_parts(local, root),
                    producers,
                    persistent: None,
                },
            );
        }
        choices
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_ir::{Monoid, Uniform};

    #[test]
    fn traced_frame_prices_the_direct_work_and_the_competing_index_read() {
        use crate::egraph::decision::Site;
        use crate::runtime::tiles::{FrameInput, FramePrices, Frontier};
        use std::sync::{Arc, Mutex};

        let t = Uniform::new(0.);
        let field = Kernel::min_over(8, |i| {
            let a = i.add(&t.kernel());
            let b = a.mul(&a).add(&a);
            let dx = Kernel::x().sub(&b.mul(&b));
            dx.mul(&dx).add(&Kernel::y())
        });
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
        for (read, expected) in [(1, 1), (1_000_000, 0)] {
            let model = SearchModel::default()
                .reweighted([(("calls.materialize", "read"), read)])
                .unwrap();
            let plain = select(&model);
            assert_eq!(plain.0, expected);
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
