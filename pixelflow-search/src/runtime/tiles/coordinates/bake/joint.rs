//! Restrict a closed sub-DAG to the representatives of its joint key.
//! Its readers may depend on arbitrary frame state. The table never does.
use super::*;
use crate::representation::{JointKey, JointSort};
use pixelflow_ir::LatticeShape;

impl Domain<'_> {
    pub(in crate::runtime::tiles) fn joint(
        &self,
        a: &ExprArena,
        root: ExprId,
    ) -> BTreeMap<ExprId, BakedOffer> {
        let shape = LatticeShape::new(self.extent);
        let cuts = JointKey::boundaries(a.term(root), shape);
        let mut offers = BTreeMap::new();
        if cuts.is_empty() {
            return offers;
        }

        // Making a table can force a previously guarded expression. A
        // mandatory reader suffices, otherwise require total arithmetic.
        // A pointwise lookup cannot replace a continuous function inside
        // a symbolic derivative, including through a second shared user.
        let mut differentiated = a.dag().side_table(false);
        let mut needed = a.dag().side_table(false);
        needed[a.at(root)] = true;
        for n in a.dag().iter().rev() {
            if differentiated[n] || matches!(*n, ExprData::Op(OpKind::Dwrt)) {
                for c in n.children() {
                    differentiated[c] = true;
                }
            }
            if !needed[n] {
                continue;
            }
            if let ExprData::Op(op) = *n {
                for (i, c) in n.children().enumerate() {
                    if op != OpKind::If || i == 0 {
                        needed[c] = true;
                    }
                }
            }
        }
        for (node, sort) in cuts {
            if differentiated[node] || (!needed[node] && !node.descendants().all(total)) {
                continue;
            }
            let id = a.id_of(node);
            let mut body = ExprArena::new();
            let base = body.splice(a, id);
            let Some(key) = JointKey::prove(body.term(base), shape, [0.5; 2]) else {
                continue;
            };
            if key.keys() > CENTER_LIMIT {
                continue;
            }
            let decl = BufferDecl {
                id: BufferIdentity::mint(),
                width: key.keys(),
                height: 1,
            };
            // Table producers receive *integer* offsets. Reconstruct the
            // exact pixel centre (k + 1/2, 1/2) in the original expression.
            let k = body.push_var(0);
            let half = body.push_const(0.5);
            let px = body.push_binary(OpKind::Add, k, half);
            let value = body.substitute_vars_with(base, &[(0, px), (1, half)]);
            let stored = match sort {
                JointSort::Real => value,
                JointSort::Word => body.push_unary(OpKind::Float, value),
                JointSort::Mask => {
                    let one = body.push_const(1.);
                    let zero = body.push_const(0.);
                    body.push_ternary(OpKind::If, value, one, zero)
                }
            };
            let producer = Kernel::from_parts(body, stored);
            assert!(
                producer.uniforms().is_empty() && producer.buffers().is_empty(),
                "joint coordinate producer has live captures"
            );
            let mut read = ExprArena::new();
            let half = read.push_const(0.5);
            let [x, y] = [0, 1].map(|i| {
                let v = read.push_var(i);
                read.push_binary(OpKind::Sub, v, half)
            });
            let step = read.push_const(key.step() as f32);
            let index = read.push_ternary(OpKind::MulAdd, y, step, x);
            let zero = read.push_const(0.);
            let buf = read.declare_buffer(decl);
            let sample = read.push_gather(buf, index, zero);
            let restored = match sort {
                JointSort::Real => sample,
                JointSort::Word => read.push_unary(OpKind::Bits, sample),
                JointSort::Mask => read.push_binary(OpKind::Gt, sample, zero),
            };
            let projection = Projection {
                residual: Kernel::from_parts(read, restored),
                producers: vec![(decl, producer)],
                persistent: None,
            };
            assert!(
                offers
                    .insert(
                        id,
                        BakedOffer {
                            projection,
                            rows: None
                        }
                    )
                    .is_none(),
                "duplicate joint coordinate offer"
            );
        }
        offers
    }
}

fn total(n: Term<'_>) -> bool {
    use OpKind::*;
    match *n {
        ExprData::Const(_) | ExprData::Var(0..=1) => true,
        ExprData::Op(
            If | Lt | Le | Gt | Ge | Eq | Ne | Bits | Float | IntToFloat | BitAnd | BitOr | BitXor
            | IAdd | ISub | IMul | IMax | IMin | UAddSat | UMin | Popcount | Shl | Shr | Sar
            | BitMatXor | BitMatOr,
        ) => true,
        ExprData::Op(_) => total_arithmetic(n),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_ir::Uniform;

    fn base(step: f32) -> Kernel {
        Kernel::x().add(&Kernel::y().mul(&Kernel::constant(step)))
    }

    fn cuts(field: &Kernel) -> Vec<BakedOffer> {
        let mut a = ExprArena::new();
        let root = a.splice_term(field.term());
        let domain = Domain {
            extent: [64, 32],
            varies: &|_| true,
            filtered: &|_| false,
        };
        domain.joint(&a, root).into_values().collect()
    }

    #[test]
    fn one_cut_per_joint_value_even_with_shared_and_unrelated_users() {
        let clock = Uniform::new(0.).kernel();
        let f = base(3.).sin();
        let shared = f.mul(&clock).add(&clock.sub(&f)).cos();
        let other = base(2.).cos().add(&clock);
        let mut sizes: Vec<_> = cuts(&shared.mul(&other))
            .iter()
            .map(BakedOffer::samples)
            .collect();
        sizes.sort();
        assert_eq!(sizes, [64 + 2 * 31, 64 + 3 * 31]);
        assert!(cuts(&f).is_empty(), "closed output lost its copy path");
        assert!(
            cuts(&base(64.).mul(&clock)).is_empty(),
            "disjoint rows cannot overlap"
        );
        assert!(
            cuts(&f.dx().add(&f)).is_empty(),
            "derivative saw a sampled function"
        );
        let dynamic = Kernel::x().add(&Kernel::y().mul(&clock)).sin();
        assert!(cuts(&dynamic).is_empty(), "a varying slope cannot be baked");
    }

    #[test]
    fn a_guard_can_hide_an_undefined_representative() {
        let q = base(2.).sub(&Kernel::constant(1.5));
        let gate = Uniform::new(0.).kernel().gt(&Kernel::constant(0.));
        assert!(cuts(&gate.select(q.recip(), 0.)).is_empty());
        assert_eq!(cuts(&gate.select(q.sin(), 0.)).len(), 1);
    }
}
