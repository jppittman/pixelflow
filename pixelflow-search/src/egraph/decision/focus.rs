//! A caller lends only the decision's local subgraph. Positions are
//! ordered operand paths. Absence denotes a missing operand, never zero.
use super::{Evaluator, SearchModel};
use pixelflow_ir::{ExprData, Lit, Term};
use std::{borrow::Cow, sync::Arc};

/// Ordered path to one local opcode or leaf.
pub type Probe<'a> = dyn Fn(&[u16]) -> Option<u64> + 'a;
/// Sparse edits to existing named coefficient rows.
pub type Edits = Vec<((&'static str, &'static str), u32)>;
pub(super) type Focus = dyn Fn(&'static str, &Probe<'_>) -> Edits + Send + Sync;

fn token(term: Term<'_>, path: &[u16]) -> Option<u64> {
    let n = term.node();
    if let Some((&port, next)) = path.split_first() {
        let child = match n.get() {
            ExprData::Ref(r) | ExprData::Apply(r) if port == u16::MAX => r.kernel().term(),
            _ => term.at(n.children().nth(usize::from(port))?),
        };
        return token(child, next);
    }
    Some(match n.get() {
        ExprData::Op(op) => 0x100 + u64::from(op.marshal().to_bytes()[0]),
        ExprData::Reduce(h) => 0x200 + u64::from(h.fold().combine_op().marshal().to_bytes()[0]),
        ExprData::Var(i) => 0x300 + u64::from(*i),
        ExprData::Const(Lit::Real(_)) => 1,
        ExprData::Const(Lit::Int(_)) => 2,
        ExprData::Const(Lit::Mask(_)) => 3,
        ExprData::Uniform(_) => 4,
        ExprData::Buffer(_) => 5,
        ExprData::Ref(_) => 6,
        ExprData::Apply(_) => 7,
        ExprData::Param(_) => 8,
        ExprData::Placeholder(_) => panic!("local attention requires a closed binder"),
    })
}

impl SearchModel {
    /// Bind a sparse local policy. Graph-capturing policies must never use
    /// saturated graphs obtained for a different set of choices.
    #[must_use]
    pub fn with_focus(
        mut self,
        f: impl Fn(&'static str, &Probe<'_>) -> Edits + Send + Sync + 'static,
    ) -> Self {
        self.extraction_mut().evaluator.stable_focus = false;
        self.extraction_mut().evaluator.focus = Some(Arc::new(f));
        self
    }

    /// Install a pure projection of the named scope and ordered operand paths.
    /// The closure must return the same edits for the same inputs throughout
    /// this job. This permits a single selection for related row shapes.
    /// Shared graph caches still treat it as a callback.
    #[must_use]
    pub fn with_fixed_focus(
        self,
        f: impl Fn(&'static str, &Probe<'_>) -> Edits + Send + Sync + 'static,
    ) -> Self {
        let mut model = self.with_focus(f);
        model.extraction_mut().evaluator.stable_focus = true;
        model
    }
    /// Only deterministic policies can make a joint extraction decision.
    pub(crate) fn fixed_row_policy(&self) -> bool {
        let e = self.evaluator();
        e.scheduler.is_none() && e.binding_rank.is_none() && (e.focus.is_none() || e.stable_focus)
    }

    /// Whether the current policy reads ordered subgraph paths.
    #[must_use]
    pub fn has_focus(&self) -> bool {
        self.evaluator().has_local_focus()
    }

    /// Project the policy onto this root, without traversing unrelated sites.
    #[must_use]
    pub fn focused(&self, scope: &'static str, term: Term<'_>) -> Cow<'_, Self> {
        self.focused_query(scope, &|path| token(term, path))
    }

    /// Use a native graph view where the input has already been lowered.
    ///
    /// # Panics
    /// Rejects missing or duplicate coefficient names.
    #[must_use]
    pub fn focused_query(&self, scope: &'static str, probe: &Probe<'_>) -> Cow<'_, Self> {
        if let Some(ref f) = self.evaluator().focus {
            let updates = f(scope, probe);
            if !updates.is_empty() {
                return Cow::Owned(
                    self.reweighted(updates)
                        .expect("invalid local decision weights"),
                );
            }
        }
        Cow::Borrowed(self)
    }
}

impl Evaluator {
    pub(crate) fn has_local_focus(&self) -> bool {
        self.focus.is_some()
    }

    pub(crate) fn focused_row<const N: usize>(
        &self,
        scope: &'static str,
        probe: &Probe<'_>,
        super::Observation {
            site,
            columns,
            weights: prior,
            ..
        }: super::Observation<'_>,
    ) -> [u32; N] {
        let row = site.row();
        let mut weights: [u32; N] = prior.try_into().expect("coefficient row length");
        let mut seen = [false; N];
        if let Some(ref f) = self.focus {
            for ((name, column), value) in f(scope, probe) {
                if name == row {
                    let at = columns
                        .iter()
                        .position(|&c| c == column)
                        .expect("unknown local column");
                    assert!(!seen[at], "duplicate local column");
                    seen[at] = true;
                    weights[at] = value;
                }
            }
        }
        weights
    }
}
