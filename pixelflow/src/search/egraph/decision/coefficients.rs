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
    /// A dense parameter vector must cover exactly the declared coefficients.
    Width { expected: usize, actual: usize },
    /// This row or column does not exist on the current model.
    Unknown(String, String),
    /// More than one update named the same coefficient.
    Duplicate(String, String),
}

impl fmt::Display for CoefficientError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Width { expected, actual } => {
                write!(f, "expected {expected} coefficients, received {actual}")
            }
            Self::Unknown(r, c) => write!(f, "unknown decision coefficient {r}.{c}"),
            Self::Duplicate(r, c) => write!(f, "duplicate decision coefficient {r}.{c}"),
        }
    }
}
impl std::error::Error for CoefficientError {}

impl SearchModel {
    /// All tunable coefficients in the order of [`Self::coefficients`].
    /// Keep those (row, column) labels with any stored parameter vector.
    #[must_use]
    pub fn parameters(&self) -> Vec<u32> {
        self.coefficients().into_values().collect()
    }

    /// Install a complete dense vector, preserving prices and callbacks.
    /// A partial named update uses [`Self::reweighted`].
    ///
    /// # Errors
    /// Returns [`CoefficientError::Width`] on a missing or extra entry.
    pub fn with_parameters(&self, vector: &[u32]) -> Result<Self, CoefficientError> {
        let names = self.coefficients();
        if names.len() != vector.len() {
            return Err(CoefficientError::Width {
                expected: names.len(),
                actual: vector.len(),
            });
        }
        self.reweighted(names.into_keys().zip(vector.iter().copied()))
    }
}

macro_rules! path {
    ($head:ident $(.$field:ident)+) => {
        concat!(stringify!($head), $(".", stringify!($field)),+)
    };
}

/// A checkpoint names the complete matrix visible at one registry revision.
/// Earlier tables leave later decisions at their platform defaults.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecisionSchema(u32);

impl DecisionSchema {
    /// Stable identifier for serialized policies.
    #[must_use]
    pub fn version(self) -> u32 {
        self.0
    }

    /// Validate a version tag before projecting a model.
    #[must_use]
    pub fn from_version(version: u32) -> Option<Self> {
        Self::ALL.iter().copied().find(|s| s.0 == version)
    }

    /// Project before numbering any gates. Row order is always lexical.
    #[must_use]
    pub fn project(self, mut table: Coefficients) -> Coefficients {
        if self != Self::current() {
            table.retain(|(row, _), _| self.includes(row));
        }
        table
    }

    /// The last revision in the registry.
    #[must_use]
    pub fn current() -> Self {
        *Self::ALL.last().expect("empty decision registry")
    }

    /// Identify an unversioned dense table by its exact named keys.
    pub fn identify(table: &Coefficients) -> Option<Self> {
        static LABELS: std::sync::LazyLock<Vec<(DecisionSchema, Coefficients)>> =
            std::sync::LazyLock::new(|| {
                let all = SearchModel::production().coefficients();
                DecisionSchema::ALL
                    .iter()
                    .map(|&s| (s, s.project(all.clone())))
                    .collect()
            });
        LABELS
            .iter()
            .find(|(_, t)| t.len() == table.len() && t.keys().eq(table.keys()))
            .map(|(s, _)| *s)
    }
}

macro_rules! role {
    () => {
        false
    };
    (budget) => {
        true
    };
}

// A revision lists only the rows it introduces. Flatten the same declarations
// for Site::row, model export and installation, including multi-pattern sites.
macro_rules! registry {
    ($($version:literal { $($site:pat => $($field:ident).+ $([$role:ident])?,)+ })+) => {
        impl DecisionSchema {
            /// All supported revisions, oldest first.
            pub const ALL: &'static [Self] = &[$(Self($version)),+];

            /// Does this registered row exist in this revision?
            ///
            /// # Panics
            /// The row has never been registered.
            pub fn includes(self, row: &str) -> bool {
                self.0 >= metadata(row).0
            }
        }

        fn metadata(row: &str) -> (u32, bool) {
            match row {
                $($(path!($($field).+) => ($version, role!($($role)?)),)+)+
                _ => panic!("unregistered decision row {row}"),
            }
        }

        rows! { $($($site => $($field).+,)+)+ }
    };
}

/// Whether fixed-cap training must leave a registered decision unchanged.
///
/// # Panics
/// The row has never been registered.
#[must_use]
pub fn budget(row: &str) -> bool {
    metadata(row).1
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
                    Self::Band(_) | Self::Floor(_) | Self::Iterations(_) | Self::Growth(_) | Self::Call(_) | Self::Interleave(_) => {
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

// Append a revision to extend the matrix while preserving earlier checkpoints.
registry! {
1 {
    Site::Band("blitz") => exploration.blitz.loss [budget],
    Site::Band("rapid") => exploration.rapid.loss [budget],
    Site::Band("classical") => exploration.classical.loss [budget],
    Site::Growth("blitz") => exploration.blitz.growth [budget],
    Site::Growth("rapid") => exploration.rapid.growth [budget],
    Site::Growth("classical") => exploration.classical.growth [budget],
    Site::Floor("blitz") => exploration.blitz.floor [budget],
    Site::Floor("rapid") => exploration.rapid.floor [budget],
    Site::Floor("classical") => exploration.classical.floor [budget],
    Site::Iterations("blitz") => exploration.blitz.iterations [budget],
    Site::Iterations("rapid") => exploration.rapid.iterations [budget],
    Site::Iterations("classical") => exploration.classical.iterations [budget],
    Site::Ready(_) => costs.extraction.ready,
    Site::Component(_) => costs.extraction.component,
    Site::Revisit(_) => costs.extraction.revisit,
    Site::Applications(_) => exploration.applications [budget],
    Site::PartialRebuild(_) => exploration.rebuild,
    Site::FactorGuard(_) => exploration.factor_guard,
    Site::KeepChain(_) => exploration.keep_chain,
    Site::OfferPeel(_) => exploration.peel.offer,
    Site::SkipPeel(_) => exploration.peel.skip,
    Site::Expansion(_) => exploration.expansion,
    Site::Rule(_) => exploration.rule,
    Site::Guided(..) => exploration.guided,
    Site::Class(..) => exploration.class,
    Site::Match(..) => exploration.scan,
    Site::RewriteBinding(..) => exploration.binding,
    Site::Own(..) => costs.extraction.node,
    Site::TreeMember(..) | Site::SharedMember(..) => costs.extraction.member,
    Site::TreeMemberTie(..) | Site::SharedMemberTie(..) => costs.extraction.member_tie,
    Site::ComponentVisit(_) => costs.extraction.component_visit,
    Site::RootVisit(_) => costs.extraction.root_visit,
    Site::ComponentAlternative(..) => costs.extraction.component_alternative,
    Site::RootAlternative(..) => costs.extraction.root_alternative,
    Site::Trips => costs.extraction.trips,
    Site::Arms => costs.extraction.guard,
    Site::RunShared => costs.extraction.run_shared,
    Site::KeepTree => costs.extraction.keep_tree,
    Site::Tree | Site::Shared | Site::Precision { .. } => costs.extraction.choice,
    Site::Product(_) => costs.extraction.product,
    Site::Call("invoke") => boundary.invoke,
    Site::Call("template") => boundary.template,
    Site::Call("separate") => boundary.separate,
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
    Site::Interleave(1) => interleave.single,
    Site::Interleave(2) => interleave.pair,
    Site::Interleave(4) => interleave.quad,
    Site::RunHeight(_) => runs.height,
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
    Site::OpmaskReserve => allocation.opmask_reserve,
    Site::Evict(_) => allocation.evict,
    Site::EvictTie(_) => allocation.evict_tie,
    Site::CarryTie(..) => allocation.carry_tie,
    Site::CarryScope(..) => allocation.carry_scope,
    Site::EvictOrder(..) => allocation.evict_order,
    Site::ReadOrder(..) => allocation.read_order,
    Site::FlushOrder(..) => allocation.flush_order,
    Site::MoveOrder(..) => allocation.move_order,
    Site::ParameterOrder(..) => allocation.parameter_order,
    Site::NarrowOrder(..) => allocation.narrow_order,
    Site::StoreOrder(..) => allocation.store_order,
    Site::HomeOrder(..) => allocation.home_order,
    Site::Reuse(..) => allocation.reuse,
    Site::Register(..) => allocation.register,
    Site::Retie(..) => allocation.retie,
    Site::NarrowSlot(..) => allocation.narrow_slot,
    Site::VectorSlot(..) => allocation.vector_slot,
    Site::Rematerialize(..) => allocation.rematerialize,
    Site::Materialize(..) => allocation.materialize,
}
2 {
    Site::Call("band") => bands.cover,
}
3 {
    Site::Routing(_) => costs.extraction.routing,
}
4 {
    Site::ExtractionAllowance => costs.extraction.allowance [budget],
    Site::ExtractionWork => costs.extraction.effort [budget],
}
5 {
    Site::Refresh => exploration.refresh [budget],
}
}
