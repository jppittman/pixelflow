//! Precision is a constrained choice, never an equality between its arms.
//! Price the *extracted consumer* so sharing, call boundaries, conversion
//! elimination and integer display packing can change the winner.
use super::*;
use crate::ir::{operations::OperationMatrix, passes};
use crate::search::egraph::{
    EGraph, Vocabulary,
    decision::{Observation, Site, node},
    extract::{Pricing, quote, storage::Prices},
    insert::insert,
};
mod lookup;

/// A physical layout says how many instructions of each kind it replaces.
/// Use the prices charged to those members in the settled DAG. A gate on
/// the root need not be the gate on a multiply several operands below it.
#[derive(Default)]
struct MemberRates(HashMap<(Variance, OpKind), (u32, u32)>);

impl MemberRates {
    fn record(&mut self, observed: Observation<'_>) {
        let Site::Own(Some(op), axes) = observed.site else {
            return;
        };
        let weights =
            node::Weights::from_row(observed.weights.try_into().expect("invalid node row"));
        let w = match axes {
            Variance::CONST => weights.constant,
            Variance::X => weights.x,
            Variance::Y => weights.y,
            Variance::COORDS => weights.xy,
            // There is no replacement row for a free index.
            _ => return,
        };
        self.0
            .entry((axes, op))
            .and_modify(|(min, max)| {
                *min = (*min).min(w);
                *max = (*max).max(w);
            })
            .or_insert((w, w));
    }

    fn group(
        &self,
        removed: &OperationMatrix,
        root: node::Weights,
    ) -> (node::Weights, node::Weights) {
        let (mut before, mut after) = (root, root);
        for (axes, credit, issue) in [
            (Variance::CONST, &mut before.constant, &mut after.constant),
            (Variance::X, &mut before.x, &mut after.x),
            (Variance::Y, &mut before.y, &mut after.y),
            (Variance::COORDS, &mut before.xy, &mut after.xy),
        ] {
            // A newly introduced axis with no predecessor uses the
            // consumer price. Unconditioned policies do not need this pass.
            let rates = removed.row(axes).iter().filter(|(_, n)| **n != 0).map(|(op, _)| {
                self.0.get(&(axes, op)).copied().unwrap_or_else(|| {
                    eprintln!("precision: no settled {op:?} member on {axes:?}, declining its arithmetic credit");
                    (0, *issue)
                })
            });
            if let Some((min, max)) = rates.reduce(|(a, b), (c, d)| (a.min(c), b.max(d))) {
                if min != max {
                    // The matrix has counts, not source identities. Bound
                    // the saving without inventing a particular binding.
                    eprintln!(
                        "precision: mixed member rates on {axes:?}, crediting {min} and charging {max}"
                    );
                }
                *credit = min;
                *issue = max;
            }
        }
        (before, after)
    }
}

/// Charge a partial final vector as a full issue. Mixed layouts
/// replace only complete groups of these ordinary vectors.
pub(super) fn batches(shape: LatticeShape, lanes: NonZeroU32) -> LatticeShape {
    let [x, y] = shape.extent();
    LatticeShape::new([x.div_ceil(lanes.get()), y])
}

// Only open the named ancestors of an obligation. Other calls still go
// through the ordinary call matrix. Link substitutes the actual arguments
// before identifying shared choices, including repeated warped uses.
fn expose(term: Term<'_>) -> (ExprArena, ExprId) {
    let mut bodies = BTreeMap::new();
    let mut stack = vec![term];
    while let Some(t) = stack.pop() {
        for node in t.node().descendants() {
            if let ExprData::Ref(k) | ExprData::Apply(k) = node.get()
                && k.has_precision()
                && !bodies.contains_key(&k.key())
            {
                let body = k.kernel().term();
                let mut arena = ExprArena::new();
                let id = arena.splice_term(body);
                bodies.insert(k.key(), (arena, id));
                stack.push(body);
            }
        }
    }
    let mut a = ExprArena::new();
    let root = a.splice_term(term);
    let root = passes::link(&mut a, root, &bodies);
    (a, root)
}

struct Problem<'a> {
    shape: LatticeShape,
    target: RowTarget,
    // Intern the selected programs in one dictionary, without adding any
    // rules or unions. Every class here has exactly one implementation.
    settled: EGraph,
    trial: usize,
    model: &'a SearchModel,
    oracle: Option<&'a dyn tiles::invocation::LinkOracle>,
}

impl Problem<'_> {
    fn evaluate<L, E: From<OptimizationError>>(
        &mut self,
        layouts: &mut impl FnMut(&ColumnProgram, &SearchModel) -> Result<Vec<LaneLayout<L>>, E>,
        term: Term<'_>,
    ) -> Result<(u128, RowSelection<L>), E> {
        let mut row = RowSearch::new(term, self.shape).with_search(self.model);
        row.bind_oracle(self.oracle);
        let program = row.extract_ordinary(self.target)?;
        // Use the extractor's own settled price, including operand rows,
        // demand, trip counts, DAG sharing and tree vs DAG weights.
        // Re-interning the linked result accounts for cross-boundary CSE.
        // This pass runs no saturation or alternative selection.
        let term = program.term.0.term(program.term.1);
        let model = self.model.focused_demand(term);
        let mut costs = Prices {
            base: model.costs.clone(),
            calls: BTreeMap::new(),
            oracle: self.oracle,
        };
        // Keep the selected boundary. A retained call is already applied to
        // its coordinates, and cannot share internal work with the caller.
        for n in term.node().descendants() {
            if let ExprData::Ref(name) = n.get() {
                let contract = self.oracle.and_then(|o| o.contract(name.key()));
                let abi = self
                    .oracle
                    .and_then(|o| o.protocol(name.key()))
                    .or(self.target.calls);
                let scope = contract
                    .as_ref()
                    .map_or_else(|| name.variance(), |c| c.variance);
                self.settled.admit_unit(name.key(), scope);
                let price = if let Some(contract) = contract {
                    if let Some(abi) = abi {
                        let profile = contract.profile([Variance::X, Variance::Y]);
                        profile.price_with_overhead(abi, contract.call_overhead, &model)
                    } else {
                        contract.unit_price(&model.costs)
                    }
                } else {
                    let abi = abi.expect("retained call without a row ABI");
                    let body = name.kernel();
                    let local = model.focused("placement", body.term());
                    let profile = tiles::invocation::Profile::of(body, &local.costs);
                    profile.price(abi, &local)
                };
                assert!(
                    costs.calls.insert(name.key(), price).is_none(),
                    "unshared duplicate reference"
                );
            }
        }
        let entry = insert(term, &mut self.settled, Vocabulary::Runtime)
            .map_err(|reason| OptimizationError::Admission { unit: None, reason })?;
        let candidates = layouts(&program, self.model)?;
        // Observe only this one settled quote. Do not re-probe members or
        // collect alternative prices from saturation, earlier trials or
        // the target's own legalizer.
        let measured = if model.has_focus() && !candidates.is_empty() {
            let rates = Arc::new(Mutex::new(MemberRates::default()));
            let sink = Arc::clone(&rates);
            costs.base = (*model)
                .clone()
                .also_observe(move |row| {
                    sink.lock()
                        .expect("precision rate observer poisoned")
                        .record(row);
                })
                .costs;
            Some(rates)
        } else {
            None
        };
        let prices = Pricing {
            costs: &costs,
            shape: batches(self.shape, self.target.lanes),
        };
        let price = quote(&self.settled, entry, &prices);
        let base = price.inputs;
        let policy = model.costs.extraction.at_term(term);
        let mut cost = policy.settled(
            Site::Precision {
                trial: self.trial,
                lanes: self.target.lanes.get(),
            },
            base,
            |prior| price.wire_rank(prior),
        );
        self.trial += 1;
        let mut layout = None;
        let mut dag = base.dag;
        for candidate in candidates {
            let visits = tiles::Frequencies::rows(candidate.groups);
            let arithmetic = |m: &OperationMatrix, weights: node::Weights| {
                let [constant, x, y, xy] = m
                    .contract(self.model.costs.costs())
                    .expect("lane arithmetic overflow");
                let [c, nx, ny, nxy] = visits.0.map(u128::from);
                weights.dot(node::Inputs {
                    constant: constant.checked_mul(c).expect("constant work overflow"),
                    x: x.checked_mul(nx).expect("X work overflow"),
                    y: y.checked_mul(ny).expect("Y work overflow"),
                    xy: xy.checked_mul(nxy).expect("XY work overflow"),
                    ..Default::default()
                })
            };
            let root = policy.node();
            let (before, after) = measured.as_ref().map_or((root, root), |rates| {
                rates
                    .lock()
                    .expect("precision rate observer poisoned")
                    .group(&candidate.removed, root)
            });
            let removed = arithmetic(&candidate.removed, before);
            let issued = arithmetic(&candidate.issued, after)
                .checked_add(policy.routing(self.trial, candidate.routing))
                .expect("routing cost overflow");
            // Preserve edge, sharing and node features. Only the issued
            // instruction work for these complete groups changes.
            let adjust = |work: u128| {
                work.checked_add(issued)
                    .and_then(|x| x.checked_sub(removed))
                    .expect("layout replaces more work than the settled program contains")
            };
            let inputs = crate::search::egraph::decision::choice::Inputs {
                dag: adjust(base.dag),
                tree: adjust(base.tree),
                ..base
            };
            let quote = policy.settled(
                Site::Precision {
                    trial: self.trial,
                    lanes: candidate.lanes.get(),
                },
                inputs,
                |prior| price.wire_rank(prior),
            );
            self.trial += 1;
            if quote < cost {
                cost = quote;
                layout = Some(candidate.layout);
                dag = inputs.dag;
            }
        }
        Ok((
            cost,
            RowSelection {
                program,
                layout,
                shape: self.shape,
                lanes: self.target.lanes,
                settled: Some(dag),
            },
        ))
    }
}

impl RowSearch<'_> {
    pub(super) fn extract_precision<L, E: From<OptimizationError>>(
        &self,
        target: RowTarget,
        mut layouts: impl FnMut(&ColumnProgram, &SearchModel) -> Result<Vec<LaneLayout<L>>, E>,
    ) -> Result<RowSelection<L>, E> {
        let mut problem = Problem {
            shape: self.shape,
            target,
            model: self.model,
            oracle: self.oracle,
            settled: EGraph::new(),
            trial: 0,
        };
        Implementations::new(self.input.term(), None)?
            .sweep(|live, root| problem.evaluate(&mut layouts, live.term(root)))
    }
}

// Each implementation keeps the original input ABI. Optional tables
// extend that ABI only for the assignments that actually use them.
struct Implementations {
    arena: ExprArena,
    root: ExprId,
    original_buffers: Option<usize>,
}

impl Implementations {
    fn new(term: Term<'_>, bank: Option<&mut lookup::Bank>) -> Result<Self, OptimizationError> {
        let (mut arena, mut root) = expose(term);
        assert!(
            arena
                .at(root)
                .descendants()
                .any(|n| matches!(*n, ExprData::Precision(_))),
            "precision obligation lost during linking"
        );
        // A value certificate cannot justify differentiating a rounded word
        // or a table read. Let the IR decide which operands need derivatives
        // while it can still see those obligations. A step may consume none.
        if arena
            .at(root)
            .descendants()
            .any(|n| matches!(*n, ExprData::Op(OpKind::Dwrt)))
        {
            root = passes::link_derivative_operands(&mut arena, root);
            root = passes::lower_dwrt(&mut arena, root).map_err(OptimizationError::Derivative)?;
        }
        let original = arena.buffers().len();
        if let Some(bank) = bank {
            root = bank.extend(&mut arena, root);
        }
        let original_buffers = (arena.buffers().len() > original).then_some(original);
        Ok(Self {
            arena,
            root,
            original_buffers,
        })
    }

    // Both frame planning and native layout selection visit the same assignments.
    // Only the winning concrete program crosses an exact optimization boundary.
    fn sweep<T, E>(
        self,
        mut price: impl FnMut(ExprArena, ExprId) -> Result<(u128, T), E>,
    ) -> Result<T, E> {
        let Self {
            arena,
            root,
            original_buffers,
        } = self;
        let sites: BTreeMap<_, _> = arena
            .at(root)
            .descendants()
            .filter_map(|n| {
                if let ExprData::Precision(p) = n.get() {
                    p.check(n.child_count());
                    Some((arena.id_of(n), p.alternatives.len()))
                } else {
                    None
                }
            })
            .collect();
        let mut evaluate = |assignments: &BTreeMap<ExprId, usize>| {
            let mut live = ExprArena::new();
            // Keep the positional ABI. Newly offered capture slots are
            // declared lazily, in first-use order, for the chosen path.
            let count = original_buffers.unwrap_or(arena.buffers().len());
            for &d in &arena.buffers()[..count] {
                live.declare_buffer(d);
            }
            for &u in arena.uniforms() {
                live.declare_uniform(u);
            }
            let entry = live.splice_precision(&arena, root, |site| assignments[&site]);
            price(live, entry)
        };
        let mut assignment: BTreeMap<_, _> = sites.keys().map(|&id| (id, 0)).collect();
        let mut best = evaluate(&assignment)?;
        // One deterministic bottom-up sweep. A single site is exhaustive.
        // Across many sites the search grows as 1 + sum(arity - 1), not the
        // Cartesian product. Ties preserve the incumbent. Shared uses move together.
        for (site, count) in sites {
            let mut winner = 0;
            for i in 1..count {
                assignment.insert(site, i);
                let candidate = evaluate(&assignment)?;
                if candidate.0 < best.0 {
                    best = candidate;
                    winner = i;
                }
            }
            assignment.insert(site, winner);
        }
        Ok(best.1)
    }
}

/// Choose an implementation before a physical planner needs exact expressions.
/// Preserve the source's captured data and the names outside constrained calls.
///
/// # Errors
/// Reports unsupported operations and derivatives without a sufficient contract.
pub fn resolve_precision(
    field: &Kernel,
    extent: [u32; 2],
    model: &SearchModel,
) -> Result<Kernel, OptimizationError> {
    if !field.term().has_precision() {
        return Ok(field.clone());
    }
    let k = resolve_term(field.term(), LatticeShape::new(extent), model)?;
    Ok(k.with_reachable_buffers_from(field))
}

pub(super) fn resolve_term(
    term: Term<'_>,
    shape: LatticeShape,
    model: &SearchModel,
) -> Result<Kernel, OptimizationError> {
    model.resolve_for_lattice(term, shape, None)
}

/// Resolve obligations in an exact CPU frame that can own immutable
/// tables. The same precision sweep also prices the complete direct DAG.
///
/// # Errors
/// Reports graph admission errors and derivatives without a sufficient contract.
pub fn resolve_frame_precision(
    field: &Kernel,
    prices: tiles::FramePrices<'_>,
) -> Result<Kernel, OptimizationError> {
    if !field.term().has_precision() {
        return Ok(field.clone());
    }
    let selected = prices.model.resolve_for_lattice(
        field.term(),
        LatticeShape::new(prices.extent),
        Some(prices.frames),
    )?;
    Ok(selected.with_reachable_buffers_from(field))
}

impl SearchModel {
    fn resolve_for_lattice(
        &self,
        term: Term<'_>,
        shape: LatticeShape,
        frames: Option<NonZeroU32>,
    ) -> Result<Kernel, OptimizationError> {
        let mut bank = lookup::Bank::default();
        let candidates = Implementations::new(term, frames.map(|_| &mut bank))?;
        let tables = bank.declarations();
        let mut settled = EGraph::new();
        let mut trial = 0;
        let selected = candidates.sweep(|live, root| {
            let candidate = Kernel::from_parts(live, root);
            // Quote the linked view to count common producers once. Keep the
            // named version for the placement search and its caller ABI.
            let linked = candidate.linked();
            let term = linked.term();
            let local = self.focused_demand(term);
            let price = if tables.is_empty() {
                let key = insert(term, &mut settled, Vocabulary::Runtime)
                    .map_err(|reason| OptimizationError::Admission { unit: None, reason })?;
                quote(
                    &settled,
                    key,
                    &Pricing {
                        costs: &local.costs,
                        shape,
                    },
                )
            } else {
                tiles::FramePrices {
                    extent: shape.extent(),
                    frames: frames.expect("precision table requires a frame horizon"),
                    model: &local,
                }
                .capture_quote(&mut settled, term, &tables)
                .map_err(|reason| OptimizationError::Admission { unit: None, reason })?
            };
            let rank = local.costs.extraction.at_term(term).settled(
                Site::Precision { trial, lanes: 1 },
                price.inputs,
                |prior| price.wire_rank(prior),
            );
            bank.audit(&candidate, trial, rank);
            trial += 1;
            Ok::<_, OptimizationError>((rank, candidate))
        })?;
        Ok(bank.bind(selected))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn group_rates(model: SearchModel, value: &Kernel) -> (u32, u32) {
        let calls = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&calls);
        let rates = Arc::new(Mutex::new(MemberRates::default()));
        let sink = Arc::clone(&rates);
        let model = model
            .observe(move |r| {
                if matches!(r.site, Site::Own(Some(OpKind::Mul), Variance::COORDS)) {
                    counter.fetch_add(1, Ordering::Relaxed);
                }
            })
            .also_observe(move |r| sink.lock().unwrap().record(r));
        let mut graph = EGraph::new();
        let root = insert(value.term(), &mut graph, Vocabulary::Runtime).unwrap();
        let _ = quote(
            &graph,
            root,
            &Pricing {
                costs: &model.costs,
                shape: LatticeShape::new([16, 4]),
            },
        );
        assert_ne!(calls.load(Ordering::Relaxed), 0, "lost outer observer");
        let mut removed = OperationMatrix::default();
        removed.record(Variance::COORDS, OpKind::Mul, 2).unwrap();
        let root = model.costs.extraction.at_term(value.term()).node();
        let (before, after) = rates.lock().unwrap().group(&removed, root);
        (before.xy, after.xy)
    }

    #[test]
    fn mixed_layout_uses_the_settled_member_rates_and_preserves_observers() {
        let key = ("costs.extraction.node", "xy");
        let x = Kernel::x();
        let y = Kernel::y();
        let one = x.mul(&y).sub(&x);
        let plain = SearchModel::default().reweighted([(key, 7)]).unwrap();
        assert_eq!(group_rates(plain.clone(), &one), (7, 7));
        let mul = 0x100 + u64::from(OpKind::Mul.marshal().to_bytes()[0]);
        let local = plain.with_focus(move |scope, probe| {
            assert_eq!(scope, "extract");
            let w = match (probe(&[]), probe(&[0])) {
                (Some(op), Some(0x300)) if op == mul => 2,
                (Some(op), _) if op == mul => 5,
                _ => 99,
            };
            vec![(key, w)]
        });
        // A root-only quote would credit 99 for a multiply paid at 2.
        assert_eq!(group_rates(local.clone(), &one), (2, 2));
        let ambiguous = x.mul(&y).sub(&x.sin().mul(&y));
        assert_eq!(group_rates(local, &ambiguous), (2, 5));
    }
}
