//! The early part of the ARM64 row checkpoint. Each entry is a directed
//! producer, consumer and input position, in quarter-cycle residual units.
//! Use typed opcodes so an IR renumbering cannot silently retarget a weight.
//! Trained on non-Rime Vesper captures and generated loops. Source checkpoint
//! SHA-256 8b5b4f67269eefc7c30fcc9e7a6107d69a4b2e1670b9c052f7a621db3204fa6c.

use super::{Isa, Target};
use pixelflow_ir::OpKind::*;
use pixelflow_search::egraph::decision::SearchModel;
use pixelflow_search::runtime::interactions::{Wire, encode};
use std::collections::BTreeMap;
use std::sync::OnceLock;

// This is a build choice. Reject misspellings even in builds that never
// compile a named row. No process can change policy underneath the JIT.
const LEARNED: bool = match option_env!("PF_PRICING") {
    None => false,
    Some(mode) => match mode.as_bytes() {
        b"target" => false,
        b"learned" => true,
        _ => panic!("PF_PRICING must be target or learned"),
    },
};

const WEIGHTS: [(Wire, i16); 43] = [
    ((Var, Sub, 0), -64),
    ((Const, Div, 0), 9),
    ((Add, Add, 0), -8),
    ((Add, Min, 0), 32),
    ((Add, MulAdd, 0), 1),
    ((Add, Recip, 0), -128),
    ((Add, Reduce, 0), 48),
    ((Sub, Sub, 0), -8),
    ((Sub, Neg, 0), -128),
    ((Sub, Le, 0), 64),
    ((Div, Sub, 0), -3),
    ((Div, Min, 0), 32),
    ((Div, Reduce, 0), 64),
    ((Neg, Div, 0), -64),
    ((Sqrt, Div, 0), -16),
    ((Rsqrt, Mul, 0), -1),
    ((Rsqrt, Min, 0), 1),
    ((Rsqrt, Reduce, 0), 46),
    ((Abs, Sub, 0), 8),
    ((Min, Reduce, 0), 50),
    ((MulAdd, Reduce, 0), 47),
    ((Recip, Add, 0), -8),
    ((Recip, Sub, 0), 16),
    ((Recip, Reduce, 0), 24),
    ((Lt, If, 0), 192),
    ((If, Sub, 0), 128),
    ((BitOr, BitOr, 0), 128),
    ((Add, Add, 1), -8),
    ((Div, MulAdd, 1), -8),
    ((Min, Add, 1), -2),
    ((MulAdd, Add, 1), -1),
    ((Recip, Add, 1), -16),
    ((Lt, BitOr, 1), 128),
    ((Reduce, Add, 1), 2),
    ((Const, MulAdd, 2), 1),
    ((Add, MulAdd, 2), -14),
    ((Sub, MulAdd, 2), -128),
    ((Mul, MulAdd, 2), -2),
    ((Sqrt, MulAdd, 2), -8),
    ((Rsqrt, MulAdd, 2), -2),
    ((MulAdd, MulAdd, 2), -8),
    ((Recip, MulAdd, 2), -60),
    ((Reduce, MulAdd, 2), -16),
];

// AOT includes a NEON entry on every native build host. A named kernel's
// digest must identify the row policy even on the cross-compiling host.
fn fingerprint(weights: &[(Wire, i16)]) -> u64 {
    let mut data = b"named-neon-rows-v1".to_vec();
    for &(wire, weight) in weights {
        data.extend_from_slice(&encode(wire).to_le_bytes());
        data.extend_from_slice(&weight.to_le_bytes());
    }
    crate::fnv1a64(&data)
}

pub(crate) fn checkpoint(kernel: &pixelflow_ir::Kernel) -> Option<u64> {
    static KEY: OnceLock<u64> = OnceLock::new();
    // The canonical link already recorded whether the caller names a body.
    // Avoid another DAG walk on every resident hit.
    (LEARNED && kernel.link_signature().composition.is_some())
        .then(|| *KEY.get_or_init(|| fingerprint(&WEIGHTS)))
}

fn bind(prior: &SearchModel) -> SearchModel {
    assert_eq!(
        prior.interaction_count(),
        0,
        "unexpected prior interactions"
    );
    let mut table = BTreeMap::new();
    for (wire, weight) in WEIGHTS {
        assert!(wire.2 < 3 && weight != 0 && (-255..=255).contains(&weight));
        assert!(
            table.insert(encode(wire), weight).is_none(),
            "duplicate wire"
        );
    }
    prior.clone().with_named_interactions(table)
}

use pixelflow_search::runtime::interactions::RowKind;
impl Target {
    /// Frame placement shares the named NEON row overlay. Saturation,
    /// schedule and allocation retain the prior.
    pub(crate) fn row_model(self, kind: RowKind) -> &'static SearchModel {
        let prior = self.search_model();
        if kind == RowKind::Anonymous || self.isa() != Isa::Neon || !LEARNED {
            return prior;
        }
        static ROWS: [OnceLock<SearchModel>; Target::SLOT_COUNT] =
            [const { OnceLock::new() }; Target::SLOT_COUNT];
        ROWS[self.slot_index()].get_or_init(|| bind(prior))
    }
}

/// The installed table and the same shape after one training update.
#[cfg(test)]
pub(crate) fn test_checkpoints() -> (u64, u64) {
    let mut altered = WEIGHTS;
    altered[0].1 += 1;
    (fingerprint(&WEIGHTS), fingerprint(&altered))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlay_keeps_the_target_policy_rows_and_wire_direction() {
        let prior = SearchModel::default();
        let fitted = bind(&prior);
        assert_eq!(prior.interaction_count(), 0);
        assert_eq!(fitted.interaction_count(), WEIGHTS.len());
        assert_eq!(prior.coefficients(), fitted.coefficients());
        assert!(WEIGHTS.contains(&((Add, MulAdd, 0), 1)));
        assert!(WEIGHTS.contains(&((Add, MulAdd, 2), -14)));
    }

    #[test]
    fn frame_overlay_stops_at_anonymous_rows_without_resetting_other_prices() {
        let mut model = bind(&SearchModel::default());
        model.calls.materialize.read = 13_579;
        let flat = model.for_rows(RowKind::Anonymous);
        assert_eq!(flat.interaction_count(), 0);
        assert_eq!(flat.coefficients(), model.coefficients());
        assert_eq!(
            model.for_rows(RowKind::Named).interaction_count(),
            WEIGHTS.len()
        );
        assert_eq!(model.interaction_count(), WEIGHTS.len());
        let custom = model.with_interactions(BTreeMap::from([(encode((Add, Mul, 1)), 2)]));
        assert_eq!(custom.for_rows(RowKind::Anonymous).interaction_count(), 1);
    }

    #[test]
    fn named_cache_entries_distinguish_the_checkpoint_and_mode() {
        use pixelflow_ir::Kernel;
        let body = Kernel::x().add(&Kernel::y()).sin();
        let caller = body.by_ref().mul(&Kernel::constant(3.));
        assert_eq!(checkpoint(&body), None);
        let (current, altered) = test_checkpoints();
        assert_eq!(checkpoint(&caller), LEARNED.then_some(current));
        assert_ne!(current, altered);
    }

    #[test]
    fn only_named_neon_rows_use_the_learned_checkpoint() {
        let target = super::super::target();
        assert!(core::ptr::eq(
            target.row_model(RowKind::Anonymous),
            target.search_model()
        ));
        let fitted = LEARNED && target.isa() == Isa::Neon;
        assert_eq!(
            core::ptr::eq(target.row_model(RowKind::Named), target.search_model()),
            !fitted
        );
        assert!(core::ptr::eq(
            target.row_model(RowKind::Named),
            target.row_model(RowKind::Named)
        ));
    }
}
