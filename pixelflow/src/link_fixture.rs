//! Shared nested-definition fixture for the lattice and compiler suites.
use crate::ir::{Kernel, Uniform};
use crate::search::egraph::decision::SearchModel;

pub(crate) fn nested(gain: Uniform) -> Kernel {
    let x = Kernel::x();
    let y = Kernel::y();
    let leaf = Kernel::sum_over(64, |i| x.mul(i).add(&gain.kernel()));
    let parent = leaf
        .by_ref()
        .at([&y, &x])
        .add(&Kernel::sum_over(32, |i| x.mul(i).add(&gain.kernel())));
    parent
        .by_ref()
        .at([y.add(&Kernel::constant(1.)), x.add(&Kernel::constant(1.))])
        .add(&leaf.by_ref())
}

pub(crate) fn held(model: &SearchModel) -> SearchModel {
    let mut held = model.clone();
    held.boundary.invoke = crate::search::runtime::tiles::invocation::Weights::ZERO;
    held
}
