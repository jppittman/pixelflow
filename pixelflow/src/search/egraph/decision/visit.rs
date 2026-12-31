//! First improvement depends on the sequence of trials. These rankings
//! permute a sweep without changing its objective or stopping conditions.
use super::{Extraction, Group, Site};

crate::search::decision::features! {
    /// Position in the original sweep, starting at zero.
    position,
    /// Number of later classes in that sweep.
    remaining,
    /// Number of members in the class.
    members,
    /// Settled work of this class under the current pass.
    work,
    /// Critical path of the incumbent.
    critical_path,
}

/// Priority within a class, before pricing the candidate and its readers.
pub mod alternative {
    crate::search::decision::features! {
        /// Original member position.
        position,
        /// Number of members after it.
        remaining,
        /// Operand ports, including repeated inputs.
        operands,
        /// Distinct child classes.
        dependencies,
    }
}

/// The two local searches have different shared work and acceptance tests.
#[derive(Clone, Copy)]
pub(in crate::search::egraph) enum Sweep {
    Component,
    Root,
}

/// The original sequence or a stable permutation. Dependency order remains
/// intact for cycle checks and the all-tie path never allocates.
pub(in crate::search::egraph) enum Order {
    Original(core::ops::Range<usize>),
    Ranked(std::vec::IntoIter<usize>),
}

impl Iterator for Order {
    type Item = usize;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Original(indices) => indices.next(),
            Self::Ranked(rows) => rows.next(),
        }
    }
}

impl Sweep {
    pub(in crate::search::egraph) fn classes(
        self,
        policy: &Extraction,
        len: usize,
        observe: impl Fn(usize) -> (Group, Inputs, super::focus::Local),
    ) -> Vec<u128> {
        let (weights, site): (_, fn(Group) -> Site) = match self {
            Self::Component => (policy.component_visit, Site::ComponentVisit),
            Self::Root => (policy.root_visit, Site::RootVisit),
        };
        if weights == Weights::ZERO && !policy.evaluator.enabled() {
            return vec![0; len];
        }
        let rows: Vec<_> = (0..len)
            .map(|i| {
                let (class, input, local) = observe(i);
                (
                    site(class),
                    input.row(),
                    local.row(site(class), COLUMNS, weights.row()),
                )
            })
            .collect();
        policy.evaluator.schedule(COLUMNS, &rows)
    }

    pub(in crate::search::egraph) fn members(
        self,
        policy: &Extraction,
        class: Group,
        observe: impl ExactSizeIterator<Item = (alternative::Inputs, super::focus::Local)>,
    ) -> Order {
        let len = observe.len();
        let (weights, site): (_, fn(Group, usize) -> Site) = match self {
            Self::Component => (policy.component_alternative, Site::ComponentAlternative),
            Self::Root => (policy.root_alternative, Site::RootAlternative),
        };
        if weights == alternative::Weights::ZERO && !policy.evaluator.enabled() {
            return Order::Original(0..len);
        }
        let ranked = policy.evaluator.ordered(
            observe.enumerate(),
            crate::search::egraph::decision::Columns(alternative::COLUMNS, weights.row()),
            |(i, (input, local))| (site(class, *i), input.row(), local.clone()),
        );
        Order::Ranked(
            ranked
                .into_iter()
                .map(|(index, _)| index)
                .collect::<Vec<_>>()
                .into_iter(),
        )
    }
}
