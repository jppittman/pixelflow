//! Prices for complete traversals of the same pixel domain. A backend
//! supplies the cost of its actual schedule and rejects unsupported tiles
//! before a comparison. The remaining columns describe outer dispatch.

use super::TilePlan;

crate::search::decision::features! {
    /// Cost in the backend's units for the requested traversal.
    backend,
    /// Number of times the inner rectangle covers the full domain.
    invocations,
    /// Number of tile indices supplied across those invocations.
    indices,
    /// Constant feature for one traversal.
    frames,
}

/// The full frame competes with all supported, proved tilings.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Matrix {
    /// The original row traversal wins ties.
    pub frame: Weights,
    /// One candidate for each factored rectangle.
    pub tile: Weights,
}

impl Matrix {
    /// Export names and coefficient rows in comparison order.
    #[must_use]
    pub fn rows(self) -> [(&'static str, Weights); 2] {
        [("frame", self.frame), ("tile", self.tile)]
    }
}

impl Default for Matrix {
    fn default() -> Self {
        let base = Weights {
            backend: 1,
            ..Weights::ZERO
        };
        Self {
            frame: base,
            tile: base,
        }
    }
}

impl Inputs {
    pub(super) fn new(plan: &TilePlan, extent: [u32; 2], backend: u128) -> Self {
        let invocations = u128::from(
            super::Tiling {
                extent,
                tile: plan.tile,
            }
            .calls(),
        );
        Self {
            backend,
            invocations,
            indices: invocations * plan.axes.len() as u128,
            frames: 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Kernel, OpKind};
    use crate::search::egraph::{
        CostModel,
        decision::{SearchModel, Site},
    };
    use crate::search::runtime::tiles::{PixelCost, pixel_tile, pixel_tile_with_search};
    use std::sync::{Arc, Mutex};

    struct Rows;
    impl PixelCost for Rows {
        fn frame_cost(&self, plan: &TilePlan) -> u128 {
            plan.cost
        }
        fn tile_cost(&self, plan: &TilePlan) -> Option<u128> {
            Some(plan.cost)
        }
    }

    #[test]
    fn flat_and_named_tiles_bind_the_same_prices_and_replay_the_rank() {
        let extent = [16, 8];
        let x = Kernel::x();
        let q = x.mul(&Kernel::constant(0.25)).floor();
        let call = x.sin().by_ref().at(&q, Kernel::y());
        assert!(call.term().node().names_a_kernel());
        for k in [q.sin(), call] {
            let term = k.term();
            assert_eq!(
                pixel_tile(&Rows, term, extent).unwrap().unwrap().tile,
                [4, 8]
            );
            let seen = Arc::new(Mutex::new(Vec::new()));
            let log = seen.clone();
            let mut model = SearchModel {
                costs: CostModel::zero(),
                ..SearchModel::default()
            }
            .observe(move |obs| {
                if let Site::Frame(tile) | Site::Tile(tile) = obs.site {
                    assert_eq!(COLUMNS, obs.columns);
                    assert_eq!(
                        obs.site.row(),
                        if tile == extent {
                            "traversal.frame"
                        } else {
                            "traversal.tile"
                        }
                    );
                    assert_eq!(
                        obs.score,
                        obs.inputs
                            .iter()
                            .zip(obs.weights)
                            .map(|(x, w)| x * u128::from(*w))
                            .sum::<u128>()
                    );
                    log.lock()
                        .unwrap()
                        .push((tile, obs.inputs.to_vec(), obs.score));
                }
            });
            // Equal zero prices keep the frame even after a default-price search.
            assert!(
                pixel_tile_with_search(&Rows, term, extent, &model)
                    .unwrap()
                    .is_none()
            );
            assert_eq!(
                seen.lock().unwrap().drain(..).collect::<Vec<_>>(),
                vec![(extent, vec![0, 1, 0, 1], 0), ([4, 8], vec![0, 4, 4, 1], 0)]
            );
            model.costs.set_cost(OpKind::Sin, 10);
            let plan = pixel_tile_with_search(&Rows, term, extent, &model)
                .unwrap()
                .unwrap();
            assert_eq!(plan.tile, [4, 8]);
            assert_eq!(plan.cost, 4 * 10);
            assert_eq!(
                seen.lock().unwrap().drain(..).collect::<Vec<_>>(),
                vec![
                    (extent, vec![1280, 1, 0, 1], 1280),
                    ([4, 8], vec![40, 4, 4, 1], 40)
                ]
            );
            model.traversal.tile.indices = 311;
            assert!(
                pixel_tile_with_search(&Rows, term, extent, &model)
                    .unwrap()
                    .is_none()
            );
            assert_eq!(seen.lock().unwrap().last().unwrap().2, 1284);
        }
    }

    #[test]
    fn scheduler_receives_the_frame_and_legal_tiles_in_one_matrix() {
        let k = Kernel::x().mul(&Kernel::constant(0.25)).floor().sin();
        let mut model = SearchModel::default();
        model.costs.set_cost(OpKind::Sin, 10);
        let extent = [16, 8];
        assert!(
            pixel_tile_with_search(&Rows, k.term(), extent, &model)
                .unwrap()
                .is_some()
        );
        let model = model.with_scheduler(|batch| {
            if matches!(batch[0].site, Site::Frame(_)) {
                assert_eq!(batch.len(), 2);
                assert!(matches!(batch[1].site, Site::Tile([4, 8])));
                assert_eq!(batch[1].columns, COLUMNS);
                return vec![0, 1];
            }
            batch.iter().map(|row| row.score).collect()
        });
        assert!(
            pixel_tile_with_search(&Rows, k.term(), extent, &model)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn a_rejected_tile_does_not_compete_at_any_price() {
        struct FrameOnly;
        impl PixelCost for FrameOnly {
            fn frame_cost(&self, _: &TilePlan) -> u128 {
                1
            }
            fn tile_cost(&self, _: &TilePlan) -> Option<u128> {
                None
            }
        }
        let k = Kernel::x().mul(&Kernel::constant(0.25)).floor();
        let mut model = SearchModel::default().observe(|obs| {
            assert!(
                !matches!(obs.site, Site::Tile(_)),
                "rejected tile entered the comparison"
            );
        });
        model.traversal.tile = Weights::ZERO;
        assert!(
            pixel_tile_with_search(&FrameOnly, k.term(), [16, 8], &model)
                .unwrap()
                .is_none()
        );
    }
}
