//! Whether to offer one additional decomposition of a halving-capable
//! range. The halve rule retains its own legality checks and budget.
use super::{Evaluator, Group, Site};
use crate::ir::KnownRange;
use crate::search::egraph::{EClassId, RewriteAction};

crate::search::decision::features! {
    /// One opportunity to peel a term.
    fixed,
    /// Exact number of visits in the original range.
    trips,
    /// Distance between consecutive indices.
    stride,
}

/// Lower price wins. Ties leave peeling to the odd epilogue.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct Matrix {
    /// Admit the extra peel to ordinary matching and budget checks.
    pub offer: Weights,
    /// Skip this peel, leaving all other rules available.
    pub skip: Weights,
}

impl Matrix {
    pub(crate) const DEFAULT: Self = Self {
        offer: Weights::ZERO,
        skip: Weights::ZERO,
    };
}

/// Discovery and execution share admission even when discovery only needs
/// to establish that some binding exists.
#[derive(Clone, Copy)]
pub(crate) struct Admission<'a> {
    pub(crate) matrix: &'a Matrix,
    pub(crate) trace: &'a Evaluator,
}

/// The particular reduction whose last summand could be split off.
pub(crate) struct Reduction {
    pub(crate) class: EClassId,
    pub(crate) range: KnownRange,
}

impl Admission<'_> {
    pub(crate) const DEFAULT: Self = Self {
        matrix: &Matrix::DEFAULT,
        trace: &Evaluator::LINEAR,
    };

    pub(crate) fn decide(
        self,
        Reduction { class, range }: Reduction,
        probe: impl Fn(&[u16]) -> Option<u64>,
        plan: impl FnOnce() -> Option<RewriteAction>,
    ) -> Option<RewriteAction> {
        if range.halve().is_none() {
            return plan();
        }
        // With identical rows a strict win is impossible. Preserve the
        // original fast decline without walking the binder-dependent body.
        if self.matrix.offer == self.matrix.skip
            && !self.trace.enabled()
            && !self.trace.has_local_focus()
        {
            return None;
        }
        // Cyclic or ill-scoped substitutions cannot earn a score.
        let action = plan()?;
        let group = Group::of(class);
        let input = Inputs {
            fixed: 1,
            trips: range.len().into(),
            stride: range.stride().into(),
        };
        let price = |site: Site, weights: Weights| {
            let values = weights.row();
            let row: [u32; COLUMNS.len()] = self.trace.focused_row(
                "peel",
                &probe,
                super::Observation::linear(site, &input.row(), super::Columns(COLUMNS, &values)),
            );
            self.trace.price(site, COLUMNS, input.row(), row)
        };
        (price(Site::OfferPeel(group), self.matrix.offer)
            < price(Site::SkipPeel(group), self.matrix.skip))
        .then_some(action)
    }
}
