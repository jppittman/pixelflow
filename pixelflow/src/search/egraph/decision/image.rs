//! Choose a physical implementation before paying for a new search.
//! The backend supplies only compatible, complete machine images. A code
//! choice never implies that captured inputs or computed pixels are equal.
use super::{SearchModel, Site};
use crate::search::runtime::tiles::cache_cost::{COLUMNS, Inputs};

/// Per-frame calls and incremental executable storage for a row schedule.
pub mod band {
    crate::search::decision::features! {
        /// Worker invocations for the frame, including the final short band.
        calls,
        /// Extra distinct resident instruction bytes beyond the required tail.
        bytes,
    }
}

/// A common fixed-point scale for time and resident executable bytes.
/// The default prefers fewer invocations. Raise bytes to prioritize space.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Bands {
    /// Cost of a complete cover, independent of which height implements it.
    pub cover: band::Weights,
}
impl Default for Bands {
    fn default() -> Self {
        Self {
            cover: band::Weights { calls: 1, bytes: 0 },
        }
    }
}

impl SearchModel {
    /// Compare legal covers on the same named coefficient row. The tail
    /// is paid for by both. On a tie keep the smaller resident program.
    #[must_use]
    pub fn prefer_short_bands(
        &self,
        full_calls: u32,
        short_calls: u32,
        added_bytes: usize,
    ) -> bool {
        assert!(
            full_calls > 0 && short_calls > full_calls,
            "invalid band count"
        );
        let weights = self.bands.cover.row();
        let rows = [(full_calls, added_bytes), (short_calls, 0)].map(|(n, bytes)| {
            let cost = band::Inputs {
                calls: n.into(),
                bytes: bytes as u128,
            };
            (Site::Call("band"), cost.row(), weights)
        });
        let prices = self.evaluator().schedule(band::COLUMNS, &rows);
        if std::env::var_os("PF_PATH_AUDIT").is_some() {
            eprintln!("BAND_COST {full_calls} {short_calls} {added_bytes} {weights:?} {prices:?}");
        }
        prices[1] <= prices[0]
    }
}

/// Measured properties of one available native entry.
#[derive(Clone, Copy, Debug)]
pub struct Image {
    /// Bytes of executable instructions in this entry.
    pub bytes: usize,
    /// Calls to cover the requested grid, including padded edges.
    pub calls: u128,
    /// Scalar positions evaluated but outside the requested rectangle.
    pub padding: u128,
}

impl SearchModel {
    /// Return a zero-based index among existing entries, or choose fresh
    /// compilation. Both choices use the cache rows and the normal scheduler
    /// and observer. Setup counts requests for a new compiled program. The
    /// amount of work common to every alternative cancels.
    ///
    /// # Panics
    /// An empty shape or a malformed scheduler response is an error.
    #[must_use]
    pub fn choose_image(&self, fresh_calls: u128, nodes: usize, offers: &[Image]) -> Option<usize> {
        assert!(fresh_calls > 0, "empty image grid");
        if offers.is_empty() {
            return None;
        }
        let input = Inputs {
            setup: 1,
            programs: 1,
            linked_nodes: nodes as u128,
            calls: fresh_calls,
            ..Inputs::default()
        };
        let mut batch = Vec::with_capacity(offers.len() + 1);
        batch.push((
            Site::Call("materialize"),
            input.row(),
            self.calls.materialize.row(),
        ));
        for image in offers {
            assert!(image.calls > 0, "empty resident grid");
            let reuse = Inputs {
                bytes: image.bytes as u128,
                calls: image.calls,
                duplicated: image.padding,
                ..Inputs::default()
            };
            batch.push((Site::Call("reuse"), reuse.row(), self.calls.reuse.row()));
        }
        let scores = self.evaluator().schedule(COLUMNS, &batch);
        let winner = scores
            .iter()
            .enumerate()
            .min_by_key(|(_, score)| *score)
            .expect("fresh candidate")
            .0;
        if std::env::var_os("PF_PATH_AUDIT").is_some() {
            eprintln!("IMAGE_CHOICE {winner} {nodes} {fresh_calls} {scores:?}");
        }
        winner.checked_sub(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn band_weights_expose_calls_and_exact_marginal_storage() {
        let model = SearchModel::default();
        assert!(!model.prefer_short_bands(8, 14, 700));
        let sized = model
            .reweighted([
                (("bands.cover", "calls"), 100),
                (("bands.cover", "bytes"), 1),
            ])
            .unwrap();
        assert!(sized.prefer_short_bands(8, 14, 700));
        assert!(sized.prefer_short_bands(8, 14, 600));
        assert!(!sized.prefer_short_bands(8, 14, 599));
        assert!(!sized.prefer_short_bands(8, 14, 0));
        let callback = sized.with_scheduler(|batch| {
            assert_eq!(batch.len(), 2);
            for row in batch {
                assert_eq!(row.site.row(), "bands.cover");
                assert_eq!(row.columns, ["calls", "bytes"]);
            }
            assert_eq!(batch[0].inputs, [8, 700]);
            assert_eq!(batch[1].inputs, [14, 0]);
            assert_eq!([batch[0].score, batch[1].score], [1500, 1400]);
            vec![0, 1]
        });
        assert!(!callback.prefer_short_bands(8, 14, 700));
    }

    #[test]
    fn the_same_legal_entries_compete_on_setup_calls_bytes_and_padding() {
        let mut model = SearchModel::default();
        let images = [
            Image {
                bytes: 20,
                calls: 1,
                padding: 8,
            },
            Image {
                bytes: 10,
                calls: 2,
                padding: 0,
            },
        ];
        assert_eq!(model.choose_image(3, 17, &images), Some(0));
        model.calls.materialize.setup = 100;
        model.calls.reuse.bytes = 1;
        assert_eq!(model.choose_image(3, 17, &images), Some(1));
        model.calls.reuse.calls = 15;
        assert_eq!(model.choose_image(3, 17, &images), Some(0));
        model.calls.reuse.duplicated = 1;
        assert_eq!(model.choose_image(3, 17, &images), Some(1));
        model.calls.materialize.setup = 40;
        assert_eq!(model.choose_image(3, 17, &images), None);
    }

    #[test]
    fn a_scheduler_can_reverse_the_choice_before_compilation() {
        let m = SearchModel::default().with_scheduler(|rows| {
            assert_eq!(rows.len(), 2);
            assert_eq!(rows[0].site.row(), "calls.materialize");
            assert_eq!(rows[1].site.row(), "calls.reuse");
            vec![0, 1]
        });
        assert_eq!(
            m.choose_image(
                1,
                3,
                &[Image {
                    bytes: 8,
                    calls: 1,
                    padding: 0
                }]
            ),
            None
        );
    }
}
