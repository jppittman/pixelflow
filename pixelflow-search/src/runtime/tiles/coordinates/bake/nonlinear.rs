//! Ashenhurst–Curtis cut through *values*, independent of the warp.
//! If every nonconstant path to H crosses one of at most two bounded
//! integer labels, equal tuples suffice. No inverse map, linearity,
//! independence of the labels, or invariance of the map is required.
use super::*;
mod span;
mod warp;
use span::Enclosures;

#[derive(Clone, Copy)]
struct Box2([[i64; 2]; 2]);

impl Box2 {
    fn grid(self) -> Option<Grid> {
        let shape = self
            .0
            .map(|[lo, hi]| u32::try_from(hi - lo + 1).expect("invalid label interval"));
        let slots = u64::from(shape[0]) * u64::from(shape[1]);
        (slots <= INDEX_LIMIT).then(|| Grid {
            origin: self.0.map(|[lo, _]| lo),
            shape,
            rows: None,
        })
    }

    fn include(&mut self, other: Self) {
        for (dst, [lo, hi]) in self.0.iter_mut().zip(other.0) {
            *dst = [dst[0].min(lo), dst[1].max(hi)];
        }
    }
}

// Order by first occurrence in the producer, not by caller arena IDs.
// None means an uncut path. The empty tuple means a closed constant.
fn join(n: Term<'_>, cuts: &SideTable<Option<Cut>>) -> Option<Cut> {
    let mut labels = [None; 2];
    for child in n.children() {
        for label in cuts[child]?.into_iter().flatten() {
            if !labels.contains(&Some(label)) {
                *labels.iter_mut().find(|x| x.is_none())? = Some(label);
            }
        }
    }
    Some(labels)
}

fn abstract_body(a: &ExprArena, id: ExprId, labels: Cut) -> Kernel {
    let mut h = ExprArena::new();
    let mut proof = ExprArena::new();
    let mut inputs = Vec::new();
    let mut inverse = Vec::new();
    for (i, label) in labels.into_iter().flatten().enumerate() {
        let port = h.push_var(u8::try_from(i).expect("invalid label port"));
        inputs.push((label, port));
        inverse.push((port, proof.splice(a, label)));
    }
    let value = h.splice_replacing(a, id, &inputs);
    assert_eq!(
        proof.splice_replacing(&h, value, &inverse),
        proof.splice(a, id),
        "label abstraction changed the original expression"
    );
    Kernel::from_parts(h, value)
}

impl Domain<'_> {
    pub(in crate::runtime::tiles) fn bounded(
        &self,
        a: &ExprArena,
        root: ExprId,
    ) -> Vec<(ExprId, BakedOffer)> {
        let trace = std::env::var_os("PF_PATH_AUDIT").is_some()
            || std::env::var_os("PF_COORDINATE_TRACE").is_some_and(|v| v == "1");
        let dag = a.dag();
        let mut live = dag.side_table(false);
        let mut derivative = dag.side_table(false);
        live[a.at(root)] = true;
        for n in dag.iter().rev() {
            if !live[n] {
                continue;
            }
            for c in n.children() {
                live[c] = true;
                derivative[c] |= derivative[n] || matches!(*n, ExprData::Op(OpKind::Dwrt));
            }
        }
        let mut bounds = Enclosures::new(a, self.extent);
        let mut valid = dag.side_table(false);
        let mut cuts = dag.side_table(None);
        let mut readers = dag.side_table(0usize);
        let mut boundary = dag.side_table(false);
        boundary[a.at(root)] = true;
        for n in dag.iter().filter(|&n| live[n]) {
            let id = a.id_of(n);
            // Do not move a read outside a binder, differentiate a table,
            // capture another buffer or depend on an interpolated label.
            // A filtered *alternative at this site* does not change
            // the direct operands of the competing exact table. A
            // filtered child would change its address and stays barred.
            valid[n] = matches!(
                *n,
                ExprData::Const(_) | ExprData::Uniform(_) | ExprData::Var(0..=1) | ExprData::Op(_)
            ) && n
                .children()
                .all(|c| valid[c] && !(self.filtered)(a.id_of(c)));
            if valid[n] {
                bounds.visit(n);
            }
            cuts[n] = match *n {
                ExprData::Const(Lit::Real(v)) if v.is_finite() => Some([None; 2]),
                ExprData::Op(OpKind::Floor)
                    if valid[n] && n.has_var() && bounds.support(id).is_some() =>
                {
                    Some([Some(id), None])
                }
                ExprData::Op(_) if valid[n] && total_arithmetic(n) => join(n, &cuts),
                _ => None,
            };
            for c in n.children() {
                readers[c] += 1;
                boundary[c] |= cuts[c] != cuts[n];
            }
        }

        // Group before rebasing. Different callers can reach different
        // parts of one immutable body through entirely different maps.
        let mut groups = BTreeMap::new();
        for n in dag.iter() {
            let Some(labels @ [Some(_), _]) = cuts[n] else {
                continue;
            };
            if derivative[n] || n.kind() == OpKind::Floor || (!boundary[n] && readers[n] < 2) {
                continue;
            }
            let support = Box2(labels.map(|l| {
                l.map_or([0, 0], |id| {
                    bounds.support(id).expect("unbounded coordinate")
                })
            }));
            if support.grid().is_none() {
                continue;
            }
            let id = a.id_of(n);
            let h = abstract_body(a, id, labels);
            let sites = groups
                .entry(h.term().key())
                .or_insert_with(|| (h.clone(), Vec::new()));
            assert_eq!(
                h.term().canonical(),
                sites.0.term().canonical(),
                "coordinate body collision"
            );
            sites.1.push((id, labels, support));
        }
        let mut out = Vec::new();
        for (h, sites) in groups.into_values() {
            let mut union = sites[0].2;
            for &(_, _, s) in &sites {
                union.include(s);
            }
            let mut tables = BTreeMap::new();
            for (id, labels, support) in sites {
                let grid = union
                    .grid()
                    .or_else(|| support.grid())
                    .expect("no legal grid for bounded cut");
                let [width, height] = grid.shape;
                let site = Site {
                    id,
                    labels,
                    shape: grid.shape,
                };
                let (table, mut read, [x, y]) = grid.absolute(a, &site, &h);
                let decl = *tables
                    .entry((grid.origin, grid.shape))
                    .or_insert_with(|| BufferDecl {
                        id: BufferIdentity::mint(),
                        width,
                        height,
                    });
                if trace {
                    eprintln!(
                        "STORAGE_LABEL {id:?} {:?} {:?} {labels:?} origin={:?} shape={:?}",
                        decl.id,
                        h.root().kind(),
                        grid.origin,
                        grid.shape
                    );
                }
                let buf = read.declare_buffer(decl);
                let r = read.push_gather(buf, x, y);
                let projection = Projection {
                    residual: Kernel::from_parts(read, r),
                    producers: vec![(decl, table)],
                    persistent: None,
                };
                out.push((
                    id,
                    BakedOffer {
                        projection,
                        rows: None,
                    },
                ));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_ir::Uniform;

    fn offers(field: &Kernel, filtered: Option<&Kernel>) -> Vec<(ExprId, BakedOffer)> {
        let mut a = ExprArena::new();
        let root = a.splice_term(field.term());
        let excluded = filtered.map(|k| a.splice_term(k.term()));
        Domain {
            extent: [64, 32],
            varies: &|_| true,
            filtered: &|id| Some(id) == excluded,
        }
        .bounded(&a, root)
    }

    #[test]
    fn the_body_is_shared_even_when_a_warp_changes_the_label_support() {
        let k = Kernel::constant;
        let t = Uniform::new(0.).kernel();
        let source = Kernel::y().sub(&t);
        let row = source.atan2(&k(1.)).floor();
        let scale = |x: Kernel| {
            let cell = x.add(&row.mul(&k(0.5))).floor();
            row.mul(&k(2.5)).add(&cell).sin()
        };
        let a = scale(Kernel::x().sin());
        let b = scale(Kernel::x().add(&t).cos().mul(&k(3.)));
        let scene = a.add(&b).add(&t);
        // The shared row can also expose one-dimensional prefixes.
        let tables: Vec<_> = offers(&scene, None)
            .into_iter()
            .filter(|(_, o)| o.projection.producers[0].1.root().kind() == OpKind::Sin)
            .collect();
        assert_eq!(tables.len(), 2);
        let mut readers = Vec::new();
        for (_, o) in tables {
            let (read, table) = o.split();
            assert!(table.producer.uniforms().is_empty());
            assert_eq!(table.producer.root().kind(), OpKind::Sin);
            assert_eq!(read.uniforms(), t.uniforms());
            assert_eq!(table.decl.width, 4);
            assert!(table.decl.height >= 8);
            readers.push(table.decl);
        }
        assert_eq!(readers[0], readers[1]);
        assert!(offers(&scene, Some(&source)).is_empty());
        assert!(offers(&scene, Some(&row)).is_empty());
        let competing = offers(&scene, Some(&a));
        assert_eq!(
            competing
                .iter()
                .filter(|(_, o)| o.projection.producers[0].1.root().kind() == OpKind::Sin)
                .count(),
            2
        );
    }

    #[test]
    fn uncut_inputs_and_unbounded_or_undefined_domains_stay_live() {
        let k = Kernel::constant;
        let t = Uniform::new(0.).kernel();
        let x = Kernel::x().add(&t);
        let row = x.sin().floor();
        let shade = row.sin();
        let frame = row.add(&t).sin();
        for source in [
            frame,
            row.add(&x).sin(),
            x.floor().sin(),
            row.recip(),
            shade.dx().add(&shade),
            x.sin().mul(&k(1e9)).floor().sin(),
        ] {
            assert!(offers(&source, None).is_empty());
        }
        let large = x.sin().mul(&k(4096.)).floor();
        assert!(
            offers(
                &large.add(&Kernel::y().cos().mul(&k(4096.)).floor()).sin(),
                None
            )
            .is_empty()
        );
    }

    #[test]
    fn one_label_can_be_bounded_by_a_vector_norm_but_not_an_unrelated_norm() {
        let t = Uniform::new(0.).kernel();
        let q = Kernel::x().add(&t);
        let len = q.mul(&q).add(&Kernel::constant(1.)).sqrt();
        let normalized = q.div(&len).floor().sin();
        let table = offers(&normalized, None);
        assert_eq!(table.len(), 1);
        assert_eq!(table[0].1.samples(), 3);
        let wrong = Kernel::y().add(&t).div(&len).floor().sin();
        assert!(offers(&wrong, None).is_empty());
    }
}
