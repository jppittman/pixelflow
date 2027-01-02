//! The decision has to change the extracted implementation.
use crate::ir::{Kernel, OpKind};
use crate::search::{
    egraph::decision::SearchModel,
    runtime::{
        interactions::encode,
        tiles::{Bake, repeated_with_search},
    },
};

fn choice(model: &SearchModel, setup: u128) -> usize {
    let x = Kernel::x();
    let call = x.sin().at([Kernel::from(Kernel::y()), Kernel::from(0.)]);
    let plan = repeated_with_search(call.term(), [32, 8], model, |_, _, _| {
        Some(Bake {
            read: x.clone(),
            setup,
        })
    })
    .expect("admit sampled call");
    let count = plan.sampled.len();
    let lowered = plan.into_kernel(&call).linked();
    let sine = lowered
        .root()
        .descendants()
        .any(|n| n.kind() == OpKind::Sin);
    assert_eq!(
        sine,
        count == 0,
        "the selected recipe must reach emitted IR"
    );
    count
}

#[test]
fn changing_only_one_operand_coefficient_changes_placement() {
    let base = SearchModel::default();
    let setup = 8 * base.costs.cost(OpKind::Sin) as u128;
    let fit = base.clone().with_interactions(
        [(encode((OpKind::Var, OpKind::Sin, 0)), 4)]
            .into_iter()
            .collect(),
    );
    let unrelated = base.clone().with_interactions(
        [(encode((OpKind::Sin, OpKind::Var, 0)), 4)]
            .into_iter()
            .collect(),
    );
    assert_eq!(choice(&base, setup), 0);
    assert_eq!(choice(&fit, setup), 1);
    assert_eq!(choice(&unrelated, setup), 0);
    assert_eq!(choice(&base, setup), 0);
}

#[test]
fn cache_matrix_reprices_the_same_call_and_keeps_direct_ties() {
    let mut model = SearchModel::default();
    let setup = 8 * model.costs.cost(OpKind::Sin) as u128;
    assert_eq!(choice(&model, setup - 1), 1);
    assert_eq!(choice(&model, setup), 0);
    model.calls.materialize.setup = 2;
    assert_eq!(choice(&model, setup - 1), 0);
    model.calls.direct.residual = 3;
    assert_eq!(choice(&model, setup - 1), 1);
}

#[test]
fn signed_operand_price_controls_exact_admission_and_the_full_horizon() {
    use crate::search::runtime::tiles::Frontier;
    use core::num::NonZeroU32;
    let field = Kernel::x().sin();
    let mut base = SearchModel::default();
    base.calls.materialize.x_reads = base.costs.cost(OpKind::Sin).try_into().unwrap();
    let quote = |m: &SearchModel| {
        Frontier::with_search(&field, NonZeroU32::new(128).unwrap(), m).estimate([32, 8])
    };
    let direct = quote(&base);
    assert_eq!(direct.count, 0);
    let weight = |v| {
        base.clone().with_interactions(
            [(encode((OpKind::Var, OpKind::Sin, 0)), v)]
                .into_iter()
                .collect(),
        )
    };
    let charged = quote(&weight(8));
    assert_eq!(charged.count, 1);
    // The producer executes once on the projected grid. X runs inside the row loop.
    assert_eq!(
        charged.signed_ticks,
        4 * i128::try_from(charged.cost).unwrap() + 32 * 8
    );
    let discounted = quote(&weight(-8));
    assert_eq!(discounted.count, 0);
    assert_eq!(
        discounted.signed_ticks,
        direct.signed_ticks - 128 * 32 * 8 * 8
    );
}
