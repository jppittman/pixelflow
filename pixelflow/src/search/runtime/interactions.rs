//! Optional sparse signed prices for producer → consumer operand ports.
//! Installing a checkpoint does not change admission or the saturation key.
use crate::ir::OpKind;
use crate::search::egraph::decision::SearchModel;
use std::{collections::BTreeMap, sync::Arc};

/// Signed wire prices use quarter units of work.
pub(crate) const SCALE: i128 = 4;

/// Validated nonzero coefficients. Unlisted wires have a price of zero.
#[derive(Debug, Clone)]
pub struct WirePrices(pub(crate) Arc<BTreeMap<u64, i16>>, Scope);

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
enum Scope {
    All,
    NamedRows,
}

/// Whether a row has named operands that can be retained as calls.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum RowKind {
    Anonymous,
    Named,
}

/// Producer, consumer and zero-based input position.
pub type Wire = (OpKind, OpKind, u32);

/// Encode a directed wire using the IR's serialized operation tags.
#[must_use]
pub fn encode((producer, consumer, port): Wire) -> u64 {
    (u64::from(port) << 16)
        | (u64::from(producer.marshal().to_bytes()[0]) << 8)
        | u64::from(consumer.marshal().to_bytes()[0])
}

impl SearchModel {
    /// Request sparse wire prices for named native row extraction. Each key
    /// packs (port, producer opcode, consumer opcode) from high to low byte.
    /// Prices are signed quarter units of the prior.
    ///
    /// # Panics
    /// Rejects an empty table, invalid opcodes, ports outside 0..3 and
    /// coefficients outside ±255 or explicitly zero.
    #[must_use]
    pub fn with_interactions(self, table: BTreeMap<u64, i16>) -> Self {
        self.install_interactions(table, Scope::All)
    }

    /// Apply the fitted overlay to frame placement and named row extraction.
    /// Anonymous producers inherit the rest of the scheduling policy.
    ///
    /// # Panics
    /// Rejects invalid weights as in [Self::with_interactions].
    #[must_use]
    pub fn with_named_interactions(self, table: BTreeMap<u64, i16>) -> Self {
        self.install_interactions(table, Scope::NamedRows)
    }

    /// Preserve the complete policy except for an inapplicable named overlay.
    /// Explicit, unscoped interaction prices apply to every row.
    #[must_use]
    pub fn for_rows(&self, kind: RowKind) -> std::borrow::Cow<'_, Self> {
        use std::borrow::Cow;
        match &self.costs.extraction.interactions {
            Some(WirePrices(_, Scope::NamedRows)) if kind == RowKind::Anonymous => {
                let mut rows = self.clone();
                rows.costs.extraction.interactions = None;
                Cow::Owned(rows)
            }
            _ => Cow::Borrowed(self),
        }
    }

    fn install_interactions(mut self, table: BTreeMap<u64, i16>, scope: Scope) -> Self {
        assert!(!table.is_empty(), "empty wire checkpoint");
        for (&key, &price) in &table {
            assert!(key >> 16 < 3, "invalid port in wire {key}");
            assert!(
                price != 0 && (-255..=255).contains(&price),
                "invalid price for wire {key}"
            );
            for opcode in [key as u8, (key >> 8) as u8] {
                assert!(
                    OpKind::all().any(|op| op.marshal().to_bytes()[0] == opcode),
                    "unknown opcode in wire {key}"
                );
            }
        }
        self.costs.extraction.interactions = Some(WirePrices(Arc::new(table), scope));
        self
    }

    /// Number of explicitly priced wires for the named row experiment.
    #[must_use]
    pub fn interaction_count(&self) -> usize {
        self.costs
            .extraction
            .interactions
            .as_ref()
            .map_or(0, |p| p.0.len())
    }
}
