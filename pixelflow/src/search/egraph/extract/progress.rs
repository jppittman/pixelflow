//! One allowance and immutable candidate cache per extraction. The two
//! objectives see identical ports, though they compute different prices.
use super::{Candidate, ExtractionObjective, Problem, Site, decision};
use core::cell::{Cell, OnceCell};
use decision::{Extraction, effort, extraction_limit, focus::Local};

#[derive(Default)]
pub(super) struct Progress {
    limit: OnceCell<u128>,
    pub(super) spent: Cell<u128>,
    pub(super) exhausted: Cell<bool>,
    local: OnceCell<Vec<OnceCell<Local>>>,
    pub(super) hits: Cell<usize>,
    pub(super) probes: Cell<usize>,
    pub(super) projected: Cell<usize>,
    pub(super) reused: Cell<usize>,
    pub(super) skipped: Cell<usize>,
    pub(super) trials: Cell<usize>,
    pub(super) deltas: Cell<usize>,
    pub(super) wins: Cell<usize>,
}
impl Progress {
    pub(super) fn begin(&self, problem: Problem<'_>, policy: &Extraction) {
        self.limit.get_or_init(|| {
            let graph = problem.graph();
            let input = extraction_limit::Inputs {
                fixed: 1,
                classes: graph.len() as u128,
                alternatives: (graph.slot_count() - graph.len()) as u128,
                applications: problem.egraph().allowance.unwrap_or_default().into(),
            };
            policy.evaluator.price(
                Site::ExtractionAllowance,
                extraction_limit::COLUMNS,
                input.row(),
                policy.allowance.row(),
            )
        });
    }
    pub(super) fn limit(&self) -> u128 {
        self.limit.get().copied().unwrap_or_default()
    }

    pub(super) fn debit(&self, policy: &Extraction, input: effort::Inputs) -> bool {
        if self.exhausted.get() {
            return false;
        }
        let cost = policy.evaluator.price(
            Site::ExtractionWork,
            effort::COLUMNS,
            input.row(),
            policy.effort.row(),
        );
        let next = self
            .spent
            .get()
            .checked_add(cost)
            .expect("extraction debit overflow");
        if next > self.limit() {
            self.exhausted.set(true);
            return false;
        }
        self.spent.set(next);
        true
    }

    pub(super) fn local(
        &self,
        problem: Problem<'_>,
        policy: &Extraction,
        choice: Candidate,
    ) -> Local {
        let eval = &policy.evaluator;
        if !eval.has_local_focus() {
            return Local::default();
        }
        let graph = problem.graph();
        let read = || {
            eval.candidate(
                problem.egraph(),
                problem.egraph().node(graph.node_id(choice)),
            )
        };
        if !eval.reusable() {
            return read();
        }
        let slots = self.local.get_or_init(|| {
            if let Some(rows) = eval.members(problem) {
                self.probes.set(rows.len());
                rows.into_iter().map(OnceCell::from).collect()
            } else {
                vec![OnceCell::new(); graph.slot_count()]
            }
        });
        let slot = &slots[graph.slot(choice)];
        if let Some(value) = slot.get() {
            self.hits.set(self.hits.get() + 1);
            return value.clone();
        }
        self.probes.set(self.probes.get() + 1);
        slot.get_or_init(read).clone()
    }

    pub(super) fn trace(&self, objective: ExtractionObjective) {
        if std::env::var_os("PF_PATH_AUDIT").is_some() {
            eprintln!(
                "EXTRACTION {objective:?} {} {} {} {} {} {} {} {} {} {} {}",
                self.limit(),
                self.spent.get(),
                usize::from(self.exhausted.get()),
                self.probes.get(),
                self.hits.get(),
                self.projected.get(),
                self.reused.get(),
                self.skipped.get(),
                self.trials.get(),
                self.deltas.get(),
                self.wins.get()
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::search::egraph::CostModel;
    fn fixture() -> (EGraph, EClassId) {
        let mut graph = EGraph::new();
        let x = graph.add(ENode::Var(0));
        let y = graph.add(ENode::Var(1));
        let a = graph.add(ENode::apply(OpKind::Neg, &[x]));
        let b = graph.add(ENode::apply(OpKind::Abs, &[x]));
        let c = graph.add(ENode::apply(OpKind::Max, &[x, a]));
        let v = graph.union(b, c);
        let sum = graph.add(ENode::apply(OpKind::Add, &[a, v]));
        let root = graph.add(ENode::apply(OpKind::Add, &[sum, y]));
        graph.rebuild();
        (graph, root)
    }

    #[test]
    fn an_exhausted_budget_keeps_a_complete_incumbent() {
        let (g, root) = fixture();
        let mut costs = CostModel::latency_prior();
        costs.extraction.allowance = Default::default();
        let tree = extract_dag(&g, root, &costs);
        assert_eq!(tree.report.allowance, 0);
        assert_eq!(tree.report.spent, 0);
        assert!(tree.report.exhausted);
        assert_eq!(tree.report.objective, ExtractionObjective::TreeOnly);
        let _ = tree.to_arena(g.as_frozen());
        costs.extraction.allowance.fixed = 10000;
        let both = extract_dag(&g, root, &costs);
        assert!(both.report.shared_pass.is_some());
        assert!(!both.report.exhausted);
        assert!(both.report.spent > 0 && both.report.spent <= 10000);
        costs.extraction.effort.sweeps = 10001;
        let cut = extract_dag(&g, root, &costs);
        assert!(cut.report.exhausted);
        assert_eq!(cut.choices, tree.choices);
    }

    #[test]
    fn independent_arm_controls_report_their_actual_allowance() {
        let (g, root) = fixture();
        let mut costs = CostModel::latency_prior();
        costs.extraction.allowance = decision::extraction_limit::Weights {
            fixed: 2,
            ..Default::default()
        };
        let (tree, shared) = extract_dag_objectives(&g, root, &costs, LatticeShape::POINT);
        assert_eq!(tree.report.allowance, 2);
        assert_eq!(tree.report.spent, 0);
        assert_eq!(shared.report.allowance, 2);
        assert_eq!(shared.report.spent, 2);
        assert!(shared.report.exhausted);
    }

    #[test]
    fn zero_edit_focus_keeps_the_platform_selection() {
        let (g, root) = fixture();
        let prior = decision::SearchModel::default();
        let fixed = prior.clone().with_fixed_focus(|_, _| Vec::new());
        let baseline = extract_dag(&g, root, &prior.costs);
        let compared = extract_dag(&g, root, &fixed.costs);
        assert_eq!(baseline.choices, compared.choices);
        assert_eq!(baseline.dag_cost, compared.dag_cost);
        assert_eq!(baseline.report, compared.report);
    }
}
