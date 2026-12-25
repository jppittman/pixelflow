//! Restrict a sub-DAG to one representative per joint coordinate.
//! Its live scalar inputs determine the table's lifetime.
use super::*;
use crate::representation::{JointKey, JointSort};
use pixelflow_ir::LatticeShape;

impl Domain<'_> {
    pub(in crate::runtime::tiles) fn joint(
        &self,
        a: &ExprArena,
        root: ExprId,
    ) -> (BTreeMap<ExprId, BakedOffer>, BTreeMap<ExprId, Projection>) {
        let shape = LatticeShape::new(self.extent);
        let cuts = JointKey::boundaries(a.term(root), shape, self.varies);
        if cuts.is_empty() {
            return Default::default();
        }
        let trace = std::env::var_os("PF_PATH_AUDIT").is_some()
            || std::env::var_os("PF_COORDINATE_TRACE").is_some_and(|v| v == "1");
        let mut closed = BTreeMap::new();
        let mut changing = BTreeMap::new();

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
        for (node, sort, key) in cuts {
            let id = a.id_of(node);
            if key.keys() > CENTER_LIMIT
                || differentiated[node]
                || (!needed[node] && !node.descendants().all(total))
            {
                continue;
            }
            let mut body = ExprArena::new();
            let base = body.splice(a, id);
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
            let producer = self.close(body, stored);
            let fixed = producer.uniforms().is_empty();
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
            if trace {
                eprintln!(
                    "JOINT_OFFER {id:?} {:?} step={} keys={} closed={fixed}",
                    decl.id,
                    key.step(),
                    key.keys()
                );
            }
            if fixed {
                let offer = BakedOffer {
                    projection,
                    rows: None,
                };
                assert!(
                    closed.insert(id, offer).is_none(),
                    "duplicate joint capture"
                );
            } else {
                assert!(
                    changing.insert(id, projection).is_none(),
                    "duplicate joint refresh"
                );
            }
        }
        (closed, changing)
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
        domain.joint(&a, root).0.into_values().collect()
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
    fn lifetime_changes_keep_both_the_prefix_and_the_live_reader() {
        let t = Uniform::new(0.);
        let prefix = base(2.).cos();
        let live = prefix.add(&t.kernel()).sin();
        let field = live.add(&Kernel::x());
        let mut a = ExprArena::new();
        let root = a.splice_term(field.term());
        let prefix = a.splice_term(prefix.term());
        let live = a.splice_term(live.term());
        let domain = Domain {
            extent: [64, 32],
            varies: &|_| true,
            filtered: &|_| false,
        };
        let (closed, changing) = domain.joint(&a, root);
        assert_eq!((closed.len(), changing.len()), (1, 1));
        assert_eq!(closed[&prefix].samples(), 126);
        let (decl, body) = &changing[&live].producers[0];
        assert_eq!([decl.width, decl.height], [126, 1]);
        assert_eq!(body.uniforms(), t.kernel().uniforms());
        let fixed = Domain {
            varies: &|_| false,
            ..domain
        };
        let (closed, changing) = fixed.joint(&a, root);
        assert!(changing.is_empty());
        assert_eq!(closed.len(), 1);
        assert_eq!(closed[&live].samples(), 126);
    }

    #[test]
    fn keep_the_word_and_mask_decoders_for_changing_inputs() {
        let t = Uniform::new(0.);
        let mut a = ExprArena::new();
        let q = a.splice_term(base(2.).add(&t.kernel()).term());
        let x = a.push_var(0);
        let zero = a.push_const(0.);
        let word = a.push_unary(OpKind::Bits, q);
        let xword = a.push_unary(OpKind::Bits, x);
        let both = a.push_binary(OpKind::BitXor, word, xword);
        let mask = a.push_binary(OpKind::Gt, q, zero);
        let selected = a.push_ternary(OpKind::If, mask, both, xword);
        let root = a.push_binary(OpKind::BitOr, selected, both);
        let domain = Domain {
            extent: [64, 32],
            varies: &|_| true,
            filtered: &|_| false,
        };
        let (_, changing) = domain.joint(&a, root);
        for (id, decoder) in [(word, OpKind::Bits), (mask, OpKind::Gt)] {
            let read = changing[&id].residual.root();
            assert_eq!(read.kind(), decoder);
            assert_eq!(read.kids()[0].kind(), OpKind::Gather);
        }
    }

    #[test]
    fn live_cuts_respect_derivatives_and_do_not_force_a_guarded_reciprocal() {
        let t = Uniform::new(0.).kernel();
        let q = base(2.).add(&t);
        let gate = t.gt(&Kernel::constant(0.));
        for field in [q.dx().add(&q), gate.select(q.recip(), Kernel::x())] {
            let mut a = ExprArena::new();
            let root = a.splice_term(field.term());
            let domain = Domain {
                extent: [64, 32],
                varies: &|_| true,
                filtered: &|_| false,
            };
            let (_, changing) = domain.joint(&a, root);
            assert!(changing.is_empty());
        }
    }

    #[test]
    fn a_guard_can_hide_an_undefined_representative() {
        let q = base(2.).sub(&Kernel::constant(1.5));
        let gate = Uniform::new(0.).kernel().gt(&Kernel::constant(0.));
        assert!(cuts(&gate.select(q.recip(), 0.)).is_empty());
        assert_eq!(cuts(&gate.select(q.sin(), 0.)).len(), 1);
    }
}
