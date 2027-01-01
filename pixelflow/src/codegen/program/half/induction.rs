//! Strength reduction of an exact quantized expression on nested sweeps.
//! The same interpreter that lowers bounded kernels proves this form.
use super::*;
use crate::search::representation::IndexExpr;

#[derive(Clone, Debug)]
pub(crate) struct Induction {
    pub seed: Mask,
    pub needs_batch_index: bool,
    pub step: [u16; 2],
    pub limit: u16,
    pub skip: BTreeSet<ValueId>,
}

impl Induction {
    // The register projection compiler owns the order throughout the DAG.
    pub(super) fn placed(&self, route: Route) -> Self {
        let mut placed = self.clone();
        for (pair, i) in placed
            .seed
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(route.order)
        {
            pair.copy_from_slice(&self.seed[i * 2..i * 2 + 2]);
        }
        placed
    }
}

type Form = IndexExpr<4>; // offset, row, batch, lane
pub(super) struct Coordinates<'a> {
    r: Binder,
    c: Binder,
    ops: Definitions<'a>,
    definitions: BTreeMap<ValueId, &'a Def>,
    readers: BTreeMap<ValueId, usize>,
    forms: BTreeMap<ValueId, Form>,
}

impl Coordinates<'_> {
    pub(super) fn upper(&self, id: ValueId) -> Option<u32> {
        self.forms.get(&id)?.unsigned_max()
    }
}

impl Plan<()> {
    // Scaled produces both words and a packed value. Induction produces
    // only the packed value, so ordinary readers need its inverse projection.
    fn replace_conversion(&mut self, out: ValueId, schedule: &[Def]) {
        if schedule.iter().any(|d| {
            !matches!(
                self.actions.get(&d.value),
                Some(Action::Compute(..) | Action::Fused)
            ) && operands(&d.op).any(|arg| arg == out)
        }) {
            self.exports.insert(out);
        }
        assert!(matches!(
            self.actions.insert(out, Action::Induction),
            Some(Action::Scaled(..))
        ));
    }

    // Derive the domain before pricing either conversion or induction.
    pub(super) fn coordinates(nest: &ScopedSchedule<Flow>, grid: Grid) -> Option<Coordinates<'_>> {
        use BinaryOp as B;
        use OpKind as O;
        use ScheduledOp::*;
        let [row, col] = nest.folds.as_slice() else {
            return None;
        };
        let origin = grid.origin?;
        if col.parent != Scope::Fold(0)
            || !row.analysis.arms.is_empty()
            || !nest.body.analysis.arms.is_empty()
        {
            return None;
        }
        let (r, c, lanes) = col.schedule.iter().find_map(|d| match d.op {
            Write {
                row, col, lanes, ..
            } => Some((row, col, lanes)),
            _ => None,
        })?;
        let all = || {
            nest.body
                .schedule
                .iter()
                .chain(&row.schedule)
                .chain(&col.schedule)
        };
        let ops: Definitions<'_> = all().map(|d| (d.value, &d.op)).collect();
        let domain = |id, axis| {
            let Reduce {
                looping, lo, hi, ..
            } = *ops[&id]
            else {
                panic!("fold missing reduction")
            };
            let range = looping.range(lo, hi)?.indices;
            if looping.binder() != axis
                || !matches!(looping, Looping::Sweep { .. })
                || range.range().start != 0
            {
                return None;
            }
            Some(range)
        };
        let rows = domain(row.reduce, r)?;
        let cols = domain(col.reduce, c)?;
        let [x, y] = grid.shape.indices();
        if rows != y || cols.stride() != u64::from(lanes) || cols.range() != x.range() {
            return None;
        }
        // Every possible stream reads the same affine forms and consumer counts.
        let definitions: BTreeMap<_, _> = all().map(|d| (d.value, d)).collect();
        let mut readers = BTreeMap::<ValueId, usize>::new();
        let mut forms = BTreeMap::<ValueId, Form>::new();
        for d in all() {
            for arg in all_operands(&d.op) {
                *readers.entry(arg).or_default() += 1;
            }
            let get = |v| forms.get(&v).copied();
            let value = match d.op {
                Const(Lit::Real(k)) => Form::literal(k),
                Uniform(p, i) if matches!(ops[&p], Context(1)) => Form::literal(origin[i as usize]),
                Var(b) if b == r => Form::index(0, rows),
                Var(b) if b == c => Form::index(1, cols),
                Lanes => Form::index(2, KnownRange::new(0..lanes.into(), 1)),
                Binary(b @ (B::Add | B::Sub | B::Mul), x, y) => {
                    get(x).zip(get(y)).and_then(|(a, z)| a.binary(b.into(), z))
                }
                MulAdd(x, y, z) | NegMulAdd(x, y, z) => {
                    let op = match d.op {
                        MulAdd(..) => O::MulAdd,
                        NegMulAdd(..) => O::NegMulAdd,
                        _ => unreachable!(),
                    };
                    let args = [x, y, z];
                    op.meaning().and_then(|m| {
                        m.eval(
                            |i| get(args[i]),
                            |_, _| None,
                            |prim, a, b| a.binary(prim, b),
                        )
                    })
                }
                _ => None,
            };
            if let Some(value) = value {
                forms.insert(d.value, value);
            }
        }
        Some(Coordinates {
            r,
            c,
            ops,
            definitions,
            readers,
            forms,
        })
    }

    pub(super) fn inductions(
        &self,
        nest: &ScopedSchedule<Flow>,
        coordinates: Coordinates<'_>,
        removed: &OperationMatrix,
    ) -> Option<Vec<(Self, OperationMatrix)>> {
        use BinaryOp as B;
        use OpKind as O;
        use ScheduledOp::*;
        let Coordinates {
            r,
            c,
            ops,
            definitions,
            readers,
            forms,
        } = coordinates;
        let col = &nest.folds[1];
        if !self
            .actions
            .values()
            .any(|a| matches!(a, Action::Scaled(..)))
        {
            return None;
        }
        let stream = |(&out, &action): (&ValueId, &Action)| {
            let Action::Scaled(input, n) = action else {
                return None;
            };
            if readers[&input] != 1 {
                return None;
            }
            let (expr, limit) = match clamp(&ops, input) {
                Some((expr, 0., hi)) => (expr, Form::literal(hi)?.unsigned(n)?[0]),
                Some(_) => return None,
                // unsigned(n) below proves the complete grid already fits.
                None => (input, u16::MAX),
            };
            let [base, dy, dx, lane] = forms.get(&expr)?.unsigned(n)?;
            if dx != lane {
                return None;
            }
            let step = [dy, dx.checked_mul(SAMPLES as u16)?];
            let mut seed = [0; SAMPLES * 2];
            for (i, bytes) in seed.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                bytes.copy_from_slice(&base.checked_add(dx.checked_mul(i as u16)?)?.to_le_bytes());
            }
            // Walk only the private slice. A dependency disappears exactly
            // when the last edge reading it has been removed.
            let mut skip = BTreeSet::new();
            let mut stack = vec![input];
            let mut cut = BTreeMap::<ValueId, usize>::new();
            while let Some(id) = stack.pop() {
                assert!(skip.insert(id), "duplicate induction removal");
                for arg in all_operands(ops[&id]) {
                    let n = cut.entry(arg).or_default();
                    *n += 1;
                    if *n == readers[&arg] {
                        stack.push(arg);
                    }
                }
            }
            let mut credit = removed.clone();
            // Charge only displaced source work. Address reconstruction was
            // introduced after the base price and has no debit to reclaim.
            replace_batches(&mut credit, axes(&self.xy, out), O::TruncToInt);
            for id in &skip {
                let d = definitions[id];
                let op = match d.op {
                    Binary(b @ (B::Min | B::Max | B::Mul), ..) => O::from(b),
                    MulAdd(..) => O::MulAdd,
                    NegMulAdd(..) => O::NegMulAdd,
                    _ => continue,
                };
                if d.variance.depends_on(c.var()) {
                    replace_batches(&mut credit, axes(&self.xy, d.value), op);
                } else if d.variance.depends_on(r.var()) {
                    credit
                        .record(Variance::Y, op, 1)
                        .expect("replaced row operation count overflow");
                }
            }
            let mut plan = self.clone();
            plan.replace_conversion(out, &col.schedule);
            // A direct load reads the integer counter even when induction
            // removed its last conversion to a floating sample.
            let needs_batch_index = col.schedule.iter().any(|d| {
                matches!(d.op, Var(v) | LoadContiguous(LoadStart::Sweep(v), _) if v == c)
                    && !skip.contains(&d.value)
            });
            plan.stream = Some(Induction {
                seed,
                step,
                limit,
                skip,
                needs_batch_index,
            });
            Some((plan, credit))
        };
        Some(self.actions.iter().filter_map(stream).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use BinaryOp as B;
    use ScheduledOp::*;
    use ValueId as V;

    fn two_conversions() -> ScopedSchedule<Flow> {
        let [row, col, lane] = [0, 1, 2].map(|slot| Binder::from_slot(slot).unwrap());
        let sweep = |binder, stride, end, body| Reduce {
            looping: Looping::Sweep { binder, stride },
            lo: Bound::Lit(0),
            hi: Bound::Lit(end),
            body: V(body),
        };
        let def = |id, op| Def {
            value: V(id),
            op,
            variance: Variance::of_var(col.var()),
        };
        let columns = vec![
            def(4, Var(col)),
            def(5, Lanes),
            def(6, Binary(B::Add, V(4), V(5))),
            def(7, Binary(B::Add, V(6), V(1))),
            def(8, Binary(B::Max, V(6), V(0))),
            def(9, Binary(B::Min, V(8), V(2))),
            def(10, Binary(B::Mul, V(9), V(3))),
            def(11, Unary(UnaryOp::TruncToInt, V(10))),
            def(12, Binary(B::Max, V(7), V(0))),
            def(13, Binary(B::Min, V(12), V(2))),
            def(14, Binary(B::Mul, V(13), V(3))),
            def(15, Unary(UnaryOp::TruncToInt, V(14))),
            def(16, Binary(B::IAdd, V(11), V(15))),
            def(17, Binary(B::BitXor, V(16), V(11))),
            def(
                18,
                Write {
                    row,
                    col,
                    lane,
                    lanes: 4,
                    value: V(17),
                },
            ),
        ];
        let mut body: Vec<_> = [0., 1., 16., 4.]
            .into_iter()
            .enumerate()
            .map(|(i, v)| Def {
                value: V(i as u64),
                op: Const(Lit::Real(v)),
                variance: Variance::CONST,
            })
            .collect();
        body.push(def(20, sweep(row, 1, 2, 19)));
        ScopedSchedule {
            product: None,
            body: ScopeRegion {
                schedule: body,
                analysis: Flow::default(),
            },
            folds: vec![
                ScopeFold {
                    parent: Scope::Body,
                    reduce: V(20),
                    extra: vec![],
                    outer: vec![],
                    schedule: vec![def(19, sweep(col, 4, 8, 18))],
                    analysis: Flow::default(),
                },
                ScopeFold {
                    parent: Scope::Fold(0),
                    reduce: V(19),
                    extra: vec![],
                    outer: vec![V(0), V(1), V(2), V(3)],
                    schedule: columns,
                    analysis: Flow::default(),
                },
            ],
        }
    }

    #[test]
    fn stream_seed_uses_the_register_compilers_permutation() {
        use crate::codegen::packed::register_map::Matrix;
        let order = [6, 1, 0, 5, 2, 7, 3, 4];
        let matrix = Matrix::new(|bit| Some(order[bit / HALF] * u32::BITS as usize + bit % HALF));
        let route = route::compile([(Op::Transpose, matrix)])
            .into_iter()
            .find(|r| r.enter == Op::Transpose)
            .expect("known permutation");
        let mut seed = [0; SAMPLES * 2];
        for (i, pair) in seed.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            *pair = (i as u16).to_le_bytes();
        }
        let stream = Induction {
            seed,
            step: [0, 1],
            limit: u16::MAX,
            needs_batch_index: false,
            skip: BTreeSet::new(),
        };
        let placed = stream.placed(route);
        let labels: Vec<_> = placed
            .seed
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| usize::from(u16::from_le_bytes(b)))
            .collect();
        assert_eq!(labels, order);
    }

    #[test]
    fn an_unclamped_coordinate_competes_on_its_actual_lattice() {
        let mut nest = two_conversions();
        // Remove both clamps. X is batch plus lane, 0..=7.
        let column = &mut nest.folds[1].schedule;
        column[6].op = Binary(B::Mul, V(6), V(3));
        column[10].op = Binary(B::Mul, V(7), V(3));
        column.retain(|d| ![V(8), V(9), V(12), V(13)].contains(&d.value));
        let grid = Grid {
            shape: LatticeShape::new([8, 2]),
            origin: Some([0., 0.]),
        };
        let facts = Plan::coordinates(&nest, grid).expect("fixed grid");
        assert_eq!(facts.upper(V(10)), Some(28));
        assert_eq!(facts.upper(V(14)), Some(32));
        let routes = [Route {
            order: core::array::from_fn(|i| i),
            enter: Op::Gather,
            exit: [Op::Lower, Op::Upper],
            with_constant: false,
        }];
        let plans = layouts(&nest, grid, &routes);
        assert!(plans.iter().any(|p| {
            p.layout
                .1
                .stream
                .as_ref()
                .is_some_and(|s| s.limit == u16::MAX)
        }));
        assert!(
            layouts(
                &nest,
                Grid {
                    origin: None,
                    ..grid
                },
                &routes
            )
            .is_empty()
        );
    }

    #[test]
    fn a_sweep_load_keeps_the_batch_index_after_coordinate_induction() {
        let mut nest = two_conversions();
        // Keep one private conversion and combine twice its value with a table read.
        let col = &mut nest.folds[1];
        let Var(c) = col.schedule[0].op else {
            panic!("missing column")
        };
        col.schedule.retain(|d| !matches!(d.value, V(7 | 12..=14)));
        for d in &mut col.schedule {
            match d.value {
                V(15) => d.op = LoadContiguous(LoadStart::Sweep(c), V(21)),
                V(16) => d.op = Binary(B::IAdd, V(11), V(11)),
                V(17) => d.op = Binary(B::BitXor, V(16), V(15)),
                _ => {}
            }
        }
        col.outer.push(V(21));
        nest.body.schedule.insert(
            0,
            Def {
                value: V(21),
                op: Table(0),
                variance: Variance::CONST,
            },
        );
        let grid = Grid {
            shape: LatticeShape::new([8, 2]),
            origin: Some([0., 0.]),
        };
        let routes = [Route {
            order: core::array::from_fn(|i| i),
            enter: Op::Gather,
            exit: [Op::Lower, Op::Upper],
            with_constant: false,
        }];
        let plans = layouts(&nest, grid, &routes);
        let stream = plans
            .iter()
            .find_map(|p| p.layout.1.stream.as_ref())
            .expect("induction");
        assert!(stream.skip.contains(&V(4)), "the sample was eliminated");
        assert!(
            stream.needs_batch_index,
            "the second read must use column four"
        );
    }

    #[test]
    fn every_proven_stream_competes_and_shared_words_survive() {
        let mut nest = two_conversions();
        let grid = Grid {
            shape: LatticeShape::new([8, 2]),
            origin: Some([0., 0.]),
        };
        let routes = [Route {
            order: core::array::from_fn(|i| i),
            enter: Op::Gather,
            exit: [Op::Lower, Op::Upper],
            with_constant: false,
        }];
        let options = layouts(&nest, grid, &routes);
        assert_eq!(options.len(), 3);
        assert!(options[0].layout.1.stream.is_none());
        for (trial, value, first) in [(1, V(11), 0), (2, V(15), 4)] {
            let plan = &options[trial].layout.1;
            assert!(matches!(plan.actions[&value], Action::Induction));
            let stream = plan.stream.as_ref().unwrap();
            assert_eq!(stream.step, [0, 32]);
            assert_eq!(
                u16::from_le_bytes(stream.seed[..2].try_into().unwrap()),
                first
            );
            assert!(stream.needs_batch_index);
            assert!(!stream.skip.contains(&V(6)), "shared coordinate omitted");
            assert_eq!(
                plan.exports.contains(&value),
                value == V(11),
                "word reader requires an inverse"
            );
            assert_eq!(
                options[trial].routing.extend,
                if value == V(11) { 8 } else { 4 }
            );
        }
        assert_eq!(
            layouts(
                &nest,
                Grid {
                    origin: None,
                    ..grid
                },
                &routes
            )
            .len(),
            1
        );
        // The first conversion now sees the lane index alone and has no matching batch step.
        nest.folds[1].schedule[4].op = Binary(B::Max, V(5), V(0));
        let later = layouts(&nest, grid, &routes);
        assert_eq!(later.len(), 2);
        assert!(matches!(
            later[1].layout.1.actions[&V(15)],
            Action::Induction
        ));
    }
}
