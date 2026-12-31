//! Price a pointwise field over repeated invocations. A frame-invariant
//! subexpression is cheap only under the hypothesis that its inputs repeat.
//! Never add that hypothesis to the common saturation as an equality.
use super::{Job, OptimizationError, runtime_optimizer, saturated_for};
use crate::ir::{ExprArena, ExprData, ExprId, LatticeShape, arena::UniformIdentity};
use crate::search::egraph::{
    CostFunction, ENode, FrozenGraph,
    and_or::Problem,
    decision::{Extraction, SearchModel, Site},
    extract::{Pricing, extract_dag_over},
};

/// Expected work across pulls, partitioned by dependence on bindings.
pub mod repeat {
    crate::search::decision::features! {
        /// Work independent of bindings.
        fixed,
        /// Work depending on exactly one binding.
        single,
        /// Work requiring several bindings or a dynamic input.
        dynamic,
    }
}

/// Estimated savings for ordering candidate cuts and binding hypotheses.
/// Higher scores are visited first. Admission still prices the whole DAG.
pub mod priority {
    crate::search::decision::features! {
        /// Arithmetic work before accounting for other consumers.
        work,
        /// Unique nodes in the candidate.
        nodes,
        /// Incoming operand edges.
        readers,
    }
}

/// Number of distinct binding specializations worth evaluating.
pub mod budget {
    crate::search::decision::features! {
        /// One search request.
        requests,
        /// Legal binding candidates in the extracted expression.
        bindings,
        /// Size of the ordinary extracted program.
        nodes,
    }
}

/// Estimate active frames. A fixed-point mixture can adjust the independent
/// guard prior without changing the caller's horizon or the legality of a read.
pub mod activity {
    /// Units of expected activity per frame.
    pub const SCALE: u32 = 1024;
    crate::search::decision::features! {
        /// All requested frames.
        frames,
        /// Under independent uniform guards with probability one half each.
        guarded,
    }
}

/// Decide whether to offer a valid reconstruction to the application search.
pub mod offer {
    crate::search::decision::features! {
        /// One opportunity to construct a plane.
        planes,
        /// Predicted active frames.
        active,
        /// Size of the reconstruction grid.
        samples,
        /// Demand per active frame.
        demanded,
    }
}

/// Estimates for extraction, discovery order and the binding search budget.
/// An estimate cannot authorize a cached read or specialize without a guard.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Matrix {
    /// Prices under the single-repeated-binding hypothesis.
    pub repeat: repeat::Weights,
    /// Potential savings per specialization.
    pub binding: priority::Weights,
    /// Potential savings per spatial cut.
    pub cut: priority::Weights,
    /// Search allowance, clamped to the number of legal bindings.
    pub budget: budget::Weights,
    /// Expected frame count, in units of [`activity::SCALE`].
    pub activity: activity::Weights,
    /// Cost of introducing the plane as a candidate.
    pub offer: offer::Weights,
    /// Work missed by omitting the candidate. Ties omit it.
    pub skip: offer::Weights,
}

impl Default for Matrix {
    fn default() -> Self {
        let work = priority::Weights {
            work: 1,
            ..priority::Weights::ZERO
        };
        Self {
            repeat: repeat::Weights {
                fixed: 1,
                single: 1,
                dynamic: 8,
            },
            activity: activity::Weights {
                guarded: activity::SCALE,
                ..activity::Weights::ZERO
            },
            offer: offer::Weights {
                planes: 1,
                ..offer::Weights::ZERO
            },
            skip: offer::Weights {
                active: 1,
                ..offer::Weights::ZERO
            },
            binding: work,
            cut: work,
            budget: budget::Weights {
                requests: 3,
                ..budget::Weights::ZERO
            },
        }
    }
}

impl SearchModel {
    /// Return the amortization horizon for an offered plane. The caller has
    /// already proved sampling legal and supplied the demand. An active count
    /// of zero cannot amortize work. The full comparison still prices reads,
    /// setup, storage and overlap with the retained graph.
    #[must_use]
    pub fn plane_horizon(
        &self,
        frames: core::num::NonZeroU32,
        guards: usize,
        grid: [u32; 2],
        demanded: u128,
    ) -> Option<core::num::NonZeroU32> {
        let requested = frames.get();
        let input = activity::Inputs {
            frames: u128::from(requested),
            guarded: u128::from(requested >> guards.min(31)),
        };
        let scaled = self.evaluator().price(
            Site::Activity,
            activity::COLUMNS,
            input.row(),
            self.temporal.activity.row(),
        );
        let active = (scaled / u128::from(activity::SCALE)).min(input.frames);
        let frames = core::num::NonZeroU32::new(active as u32)?;
        let inputs = offer::Inputs {
            planes: 1,
            active,
            samples: u128::from(grid[0]) * u128::from(grid[1]),
            demanded,
        };
        let [offer, skip] = self.evaluator().priorities(
            [Site::OfferPlane, Site::SkipPlane],
            inputs.row(),
            crate::search::egraph::decision::Columns(
                offer::COLUMNS,
                [self.temporal.offer.row(), self.temporal.skip.row()],
            ),
        );
        (offer < skip).then_some(frames)
    }
}

/// Bounded support lattice. One key may feed arbitrarily many operations.
/// A join of different keys no longer fits the single-binding cache.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Support {
    Fixed,
    One(UniformIdentity),
    Many,
}
impl Support {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Fixed, x) | (x, Self::Fixed) => x,
            (a, b) if a == b => a,
            _ => Self::Many,
        }
    }
}

/// This is a price estimate. The materializer checks the actual chosen DAG
/// independently before it is allowed to erase any input.
struct Repeated<'a> {
    graph: &'a FrozenGraph,
    support: Vec<Support>,
    model: &'a SearchModel,
}

impl<'a> Repeated<'a> {
    fn new(problem: Problem<'a>, model: &'a SearchModel) -> Self {
        let graph = problem.egraph();
        let live = problem.graph();
        let mut support = vec![Support::Fixed; graph.num_classes()];
        let mut work = Vec::new();
        for l in live.lives() {
            let class = live.class(l);
            for node in graph.nodes(class) {
                let seed = match node {
                    ENode::Uniform(u) => Support::One(u.id),
                    ENode::Buffer(_) | ENode::Param(_) | ENode::Ref { .. } => Support::Many,
                    _ => continue,
                };
                support[class.index()] = support[class.index()].join(seed);
            }
        }
        // Reach a fixed point even with cyclic classes. A class rises at most
        // twice. Unioning all alternatives can only overestimate dependency.
        work.extend(
            live.lives()
                .filter(|&l| support[live.class(l).index()] != Support::Fixed),
        );
        while let Some(child) = work.pop() {
            let fact = support[live.class(child).index()];
            for parent in live.parents(child) {
                let prev = &mut support[parent.class().index()];
                let next = prev.join(fact);
                if next != *prev {
                    *prev = next;
                    work.push(parent.live());
                }
            }
        }
        Self {
            graph,
            support,
            model,
        }
    }
}

impl CostFunction for Repeated<'_> {
    fn node_cost(&self, node: crate::search::egraph::CostNode<'_>) -> u64 {
        let dependencies = node
            .0
            .children_slice()
            .iter()
            .fold(Support::Fixed, |s, &c| {
                s.join(self.support[self.graph.find(c).index()])
            });
        let work = u128::from(self.model.costs.node_cost(node));
        let mut inputs = repeat::Inputs::default();
        match dependencies {
            Support::Fixed => inputs.fixed = work,
            Support::One(_) => inputs.single = work,
            Support::Many => inputs.dynamic = work,
        }
        let site = Site::Temporal(node.kind());
        let local = self.model.evaluator().local("placement", &|path| {
            crate::search::egraph::decision::focus::member(self.graph, node.0, path)
        });
        let score = self.model.evaluator().price(
            site,
            repeat::COLUMNS,
            inputs.row(),
            local.row(site, repeat::COLUMNS, self.model.temporal.repeat.row()),
        );
        // The DP represents a prohibitive cost by its largest word.
        u64::try_from(score).unwrap_or(u64::MAX)
    }

    fn extraction(&self) -> &Extraction {
        self.model.costs.extraction()
    }

    fn trips(&self, header: crate::ir::FoldHeader) -> u64 {
        self.model.costs.trips(header)
    }
}

/// Extract an alternative from the ordinary runtime saturation. The caller
/// supplies a linked pointwise expression. Binding identities and defaults
/// are restored after extraction, including on a canonical cache hit.
///
/// # Errors
/// Reports a refusal to admit the expression to the runtime vocabulary.
pub fn extract(
    arena: &ExprArena,
    root: ExprId,
    extent: [u32; 2],
) -> Result<(ExprArena, ExprId), OptimizationError> {
    extract_with_search(arena, root, extent, SearchModel::production())
}

/// Extract a candidate for repeated frames with the same saturation and
/// settlement policies as the ordinary traversal.
///
/// # Errors
/// Propagates a refusal to admit the expression to the runtime vocabulary.
pub fn extract_with_search(
    arena: &ExprArena,
    root: ExprId,
    extent: [u32; 2],
    model: &SearchModel,
) -> Result<(ExprArena, ExprId), OptimizationError> {
    let shape = LatticeShape::new(extent);
    let job = Job {
        input: crate::search::runtime::Prepared::new(arena.term(root)),
        leaves: &std::collections::BTreeMap::new(),
        alternatives: &[],
    };
    let obtained = saturated_for(&job, &mut runtime_optimizer(shape).model(model))
        .map_err(|reason| OptimizationError::Admission { unit: None, reason })?;
    let problem = obtained.saturated.frozen.problem();
    let demand = model.focused_demand(job.input.term());
    let dag = extract_dag_over(
        problem,
        &Pricing {
            costs: &Repeated::new(problem, &demand),
            shape,
        },
    );
    let (a, r) = dag.to_arena(problem.egraph());
    #[cfg(feature = "saturation-telemetry")]
    obtained.record(dag.report, &a, r);
    Ok(job.restore_names(&obtained.saturated, a, r))
}

/// Rank keys by the distinct spatial work they could make reusable. This
/// upper bound ignores consumers outside a cut. The final decision charges
/// the residual DAG and all required table reads.
#[must_use]
pub fn keys(arena: &ExprArena) -> Vec<UniformIdentity> {
    keys_with_search(arena, SearchModel::production())
}

/// Rank possible specialization keys at the caller's hardware prices.
#[must_use]
pub fn keys_with_search(arena: &ExprArena, model: &SearchModel) -> Vec<UniformIdentity> {
    let spatial = crate::ir::variance::table(arena.dag());
    let mut readers = arena.dag().side_table(0u128);
    for node in arena.dag().iter() {
        for child in node.children() {
            readers[child] += 1;
        }
    }
    let mut support = arena.dag().side_table(Support::Fixed);
    let mut work = std::collections::BTreeMap::new();
    for node in arena.dag().iter() {
        let fact = match *node {
            ExprData::Uniform(slot) => Support::One(arena.uniform_decl(slot).id),
            ExprData::Buffer(_) | ExprData::Param(_) | ExprData::Placeholder(_) => Support::Many,
            _ => node
                .children()
                .fold(Support::Fixed, |s, c| s.join(support[c])),
        };
        support[node] = fact;
        if let Support::One(key) = fact
            && spatial[node].depends_on_x()
            && spatial[node].depends_on_y()
        {
            // Use the last (outermost in topological order) matching node as
            // the probe for this binding's aggregated work.
            let (entry, at) = work
                .entry(key)
                .or_insert_with(|| (priority::Inputs::default(), arena.id_of(node)));
            *at = arena.id_of(node);
            entry.work = entry
                .work
                .checked_add(model.costs.cost(node.kind()) as u128)
                .expect("binding work exceeds u128");
            entry.nodes += 1;
            entry.readers += readers[node];
        }
    }
    let (keys, rows): (Vec<_>, Vec<_>) = work
        .into_iter()
        .map(|(key, (input, id))| {
            let local = model.evaluator().local("placement", &|path| {
                crate::search::egraph::decision::focus::token(arena.term(id), path)
            });
            (
                key,
                (
                    Site::Binding(key),
                    input.row(),
                    local.row(
                        Site::Binding(key),
                        priority::COLUMNS,
                        model.temporal.binding.row(),
                    ),
                ),
            )
        })
        .unzip();
    let scores = model.evaluator().schedule(priority::COLUMNS, &rows);
    let mut keys: Vec<_> = keys.into_iter().zip(scores).collect();
    keys.sort_by_key(|&(_, value)| core::cmp::Reverse(value));
    keys.into_iter().map(|(key, _)| key).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::OpKind;
    use crate::ir::{Kernel, Uniform};

    #[test]
    fn activity_and_offer_are_separately_tunable() {
        use core::num::NonZeroU32;
        let mut model = SearchModel::default();
        let predicted = |m: &SearchModel, count, guards| {
            m.plane_horizon(NonZeroU32::new(count).unwrap(), guards, [16, 4], 32)
                .map(NonZeroU32::get)
        };
        assert_eq!(predicted(&model, 8, 1), Some(4));
        assert_eq!(predicted(&model, 8, 3), None);
        assert_eq!(predicted(&model, 8, usize::MAX), None);
        model.temporal.activity = activity::Weights {
            frames: activity::SCALE / 2,
            guarded: activity::SCALE / 2,
        };
        assert_eq!(predicted(&model, 8, 1), Some(6));
        model.temporal.offer.samples = 1;
        assert_eq!(predicted(&model, 8, 1), None);
        model.temporal.skip.demanded = 2;
        assert_eq!(predicted(&model, 8, 1), Some(6));
        model.temporal.activity.frames = u32::MAX;
        assert_eq!(predicted(&model, 8, 1), Some(8));
    }

    #[test]
    fn binding_priority_follows_the_same_hardware_as_extraction() {
        let a = Uniform::new(1.);
        let b = Uniform::new(2.);
        let xy = Kernel::x().mul(&Kernel::y());
        let field = xy.add(&a.kernel()).sin().add(&xy.add(&b.kernel()).cos());
        let mut src = ExprArena::new();
        src.splice_term(field.term());
        let mut model = SearchModel::default();
        for (s, c, first) in [(7, 1, a), (1, 7, b)] {
            model.costs.set_cost(OpKind::Sin, s);
            model.costs.set_cost(OpKind::Cos, c);
            assert_eq!(keys_with_search(&src, &model)[0], first.identity());
        }
    }

    fn groups_cosine_and_root(arena: &ExprArena) -> bool {
        arena.dag().iter().any(|n| {
            matches!((n.get(), &*n.kids()), (ExprData::Op(OpKind::Add), &[l, r])
                if matches!((l.kind(), r.kind()), (OpKind::Cos, OpKind::Sqrt) | (OpKind::Sqrt, OpKind::Cos)))
        })
    }

    #[test]
    fn regroup_by_binding_on_one_frozen_graph() {
        // The ordinary tie-break groups sqrt(a) with sin(b). Over repeated
        // frames the cos(a) + sqrt(a) alternative has just one dependency.
        for default in [1.25, 3.] {
            let a = Uniform::new(default);
            let b = Uniform::new(2.);
            let xy = Kernel::x().mul(&Kernel::y());
            let left = xy.mul(&b.kernel()).sin();
            let middle = xy.mul(&a.kernel()).cos();
            let right = xy.add(&a.kernel()).sqrt();
            let field = left.add(&middle).add(&right);
            let mut src = ExprArena::new();
            let root = src.splice_term(field.linked().term());
            let normal = crate::search::runtime::optimize_runtime(
                src.term(root),
                LatticeShape::new([321, 201]),
            )
            .unwrap();
            assert!(!groups_cosine_and_root(&normal.0));
            let mut same = SearchModel::default();
            same.temporal.repeat.dynamic = 1;
            let (regular, id) = extract_with_search(&src, root, [321, 201], &same).unwrap();
            assert!(!groups_cosine_and_root(&regular.compact(id).0));
            let (arena, root) = extract(&src, root, [321, 201]).unwrap();
            let (arena, _) = arena.compact(root);
            assert!(groups_cosine_and_root(&arena));
            assert_eq!(keys(&arena)[0], a.identity());
            assert_eq!(arena.uniforms(), src.uniforms());
        }
    }
}
