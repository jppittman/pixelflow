//! The join between a compiler observation and the tuner's coefficient table.
//! The field path supplies each row name. The feature declaration supplies
//! the column names. These methods run when exporting or installing weights.

use super::{SearchModel, Site};
use std::{collections::BTreeMap, fmt};

/// Fixed-point weights indexed by `(model field path, feature name)`.
/// Hardware op prices, rule observations, hard limits and target-owned
/// product rates have their own types and remain separate.
pub type Coefficients = BTreeMap<(&'static str, &'static str), u32>;

/// A proposed coefficient could not be applied unambiguously.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoefficientError {
    /// This row or column does not exist on the current model.
    Unknown(String, String),
    /// More than one update named the same coefficient.
    Duplicate(String, String),
}

impl fmt::Display for CoefficientError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unknown(r, c) => write!(f, "unknown decision coefficient {r}.{c}"),
            Self::Duplicate(r, c) => write!(f, "duplicate decision coefficient {r}.{c}"),
        }
    }
}
impl std::error::Error for CoefficientError {}

macro_rules! path {
    ($head:ident $(.$field:ident)+) => {
        concat!(stringify!($head), $(".", stringify!($field)),+)
    };
}

macro_rules! rows {
    ($($site:pat => $($field:ident).+,)+) => {
        impl Site {
            /// The coefficient row used to score this site.
            ///
            /// # Panics
            /// The caller constructed a call or tier label that the optimizer never emits.
            #[must_use]
            pub fn row(self) -> &'static str {
                match self {
                    $($site => path!($($field).+),)+
                    Self::Band(_) | Self::Growth(_) | Self::Call(_) => {
                        panic!("unregistered decision site {self:?}")
                    }
                }
            }
        }

        impl SearchModel {
            /// Export every matrix coefficient, including zero weights
            /// and rows which were never reached in a particular run.
            #[must_use]
            pub fn coefficients(&self) -> Coefficients {
                let mut table = Coefficients::new();
                $(
                    for (column, value) in self.$($field).+.named() {
                        let key = (path!($($field).+), column);
                        assert!(table.insert(key, value).is_none(), "duplicate coefficient {key:?}");
                    }
                )+
                table
            }

            /// Return an independent model with the given weights replaced.
            /// Unlisted coefficients and the observer are preserved.
            ///
            /// # Errors
            /// Unknown and repeated entries reject the entire proposed update.
            pub fn reweighted<'a>(
                &self,
                changes: impl IntoIterator<Item = ((&'a str, &'a str), u32)>,
            ) -> Result<Self, CoefficientError> {
                let mut pending = BTreeMap::new();
                for (key, weight) in changes {
                    if pending.insert(key, weight).is_some() {
                        return Err(CoefficientError::Duplicate(key.0.into(), key.1.into()));
                    }
                }
                let mut result = self.clone();
                $(
                    for (column, value) in result.$($field).+.named_mut() {
                        if let Some(weight) = pending.remove(&(path!($($field).+), column)) {
                            *value = weight;
                        }
                    }
                )+
                if let Some((&(row, column), _)) = pending.first_key_value() {
                    return Err(CoefficientError::Unknown(row.into(), column.into()));
                }
                Ok(result)
            }
        }
    };
}

rows! {
    Site::Band("blitz") => exploration.blitz.loss,
    Site::Band("rapid") => exploration.rapid.loss,
    Site::Band("classical") => exploration.classical.loss,
    Site::Growth("blitz") => exploration.blitz.growth,
    Site::Growth("rapid") => exploration.rapid.growth,
    Site::Growth("classical") => exploration.classical.growth,
    Site::Applications(_) => exploration.applications,
    Site::FactorGuard(_) => exploration.factor_guard,
    Site::KeepChain(_) => exploration.keep_chain,
    Site::Expansion(_) => exploration.expansion,
    Site::Rule(_) => exploration.rule,
    Site::Guided(..) => exploration.guided,
    Site::Class(..) => exploration.class,
    Site::Match(..) => exploration.scan,
    Site::Own(..) => costs.extraction.node,
    Site::TreeMember(..) | Site::SharedMember(..) => costs.extraction.member,
    Site::TreeMemberTie(..) | Site::SharedMemberTie(..) => costs.extraction.member_tie,
    Site::Trips => costs.extraction.trips,
    Site::Arms => costs.extraction.guard,
    Site::RunShared => costs.extraction.run_shared,
    Site::KeepTree => costs.extraction.keep_tree,
    Site::Tree | Site::Shared => costs.extraction.choice,
    Site::RefineRound => costs.extraction.refine_round,
    Site::KeepWitness => costs.extraction.keep_witness,
    Site::RefineLimit(_) => costs.extraction.refine_limit,
    Site::Refine(..) => costs.extraction.refine,
    Site::Product(_) => costs.extraction.product,
    Site::Call("direct") => calls.direct,
    Site::Call("materialize") => calls.materialize,
    Site::Call("reuse") => calls.reuse,
    Site::Call("open") => calls.open,
    Site::Call("hold") => calls.hold,
    Site::Call("restore") => calls.restore,
    Site::Call("linked") => calls.linked,
    Site::JoinGuards => guards.together,
    Site::SeparateGuards => guards.separate,
    Site::SearchColumns => columns.search,
    Site::OrdinaryRows => columns.ordinary,
    Site::SweepRows(..) => sweep.rows,
    Site::SweepColumns(..) => sweep.columns,
    Site::SampleCounter => induction.sample,
    Site::IndexCounter => induction.index,
    Site::Frame(_) => traversal.frame,
    Site::Tile(_) => traversal.tile,
    Site::Temporal(_) => temporal.repeat,
    Site::Binding(_) => temporal.binding,
    Site::Cut(..) => temporal.cut,
    Site::BindingBudget => temporal.budget,
    Site::Activity => temporal.activity,
    Site::OfferPlane => temporal.offer,
    Site::SkipPlane => temporal.skip,
    Site::Carry(..) => allocation.carry,
    Site::VectorReserve => allocation.vector_reserve,
    Site::GeneralReserve => allocation.general_reserve,
    Site::Evict(_) => allocation.evict,
    Site::EvictTie(_) => allocation.evict_tie,
}
