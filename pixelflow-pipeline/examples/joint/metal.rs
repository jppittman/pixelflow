//! Compare complete Metal schedules on the same kernel, input and grid.
//! One model governs traversal, run-height selection and extraction in each arm.
use super::Pair;
use pixelflow_codegen::metal_bench::profile_schedules;
use pixelflow_ir::{Kernel, LatticeShape};
use pixelflow_pipeline::jit_bench::lattice::mixed_cancels;
use pixelflow_search::egraph::decision::SearchModel;

pub struct Suite(Vec<(&'static str, Kernel, LatticeShape)>);

impl Suite {
    pub fn new() -> Self {
        let (x, y, c) = (Kernel::x(), Kernel::y(), Kernel::constant);
        let stripe = |dy| y.mul(&c(dy)).floor();
        let narrow = stripe(0.125).mul(&c(2048.)).add(&x);
        let broad = stripe(0.0625).mul(&c(256.)).add(&x.mul(&c(0.125)));
        let mut ripple = x.mul(&c(0.03125)).add(&stripe(0.03125));
        for _ in 0..4 {
            ripple = ripple.sin().mul(&c(3.));
        }
        let ripple = ripple.add(&c(4.)).mul(&c(256.));
        let plane = |value: Kernel| value.trunc_to_int().into_kernel();
        Self(vec![
            (
                "metal/stripes8",
                plane(narrow),
                LatticeShape::new([1024, 512]),
            ),
            (
                "metal/stripes16",
                plane(broad),
                LatticeShape::new([1920, 1088]),
            ),
            (
                "metal/ripple32",
                plane(ripple),
                LatticeShape::new([1280, 736]),
            ),
        ])
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub(super) fn query(&self, i: usize) -> [u64; 8] {
        pixelflow_pipeline::dag_query::query(self.0[i].1.term())
    }
    pub fn name(&self, i: usize) -> &str {
        self.0[i].0
    }

    pub fn four(
        &mut self,
        i: usize,
        models: [&SearchModel; 4],
        seed: u64,
        rounds: usize,
    ) -> super::factorial::Table {
        let (name, kernel, shape) = &self.0[i];
        let result = profile_schedules(
            pixelflow_codegen::metal_bench::Trial {
                kernel,
                shape: *shape,
                seed,
                rounds,
            },
            models,
            mixed_cancels,
        )
        .unwrap_or_else(|e| panic!("{name} Metal quartet failed: {e}"));
        super::factorial::Table {
            ids: result.ids,
            changed: result.changed,
            samples: result.samples,
        }
    }
    pub fn pair(&mut self, i: usize, models: [&SearchModel; 2], seed: u64, rounds: usize) -> Pair {
        let (name, kernel, shape) = &self.0[i];
        let result = profile_schedules(
            pixelflow_codegen::metal_bench::Trial {
                kernel,
                shape: *shape,
                seed,
                rounds,
            },
            models,
            |[a, b]| a == b,
        )
        .unwrap_or_else(|e| panic!("{name} Metal comparison failed: {e}"));
        Pair {
            samples: result.samples,
            identical: result.ids[1] == 0,
            changed_outputs: result.changed[1],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires live Metal device"]
    fn run_height_only_changes_emission_once_the_tile_wins() {
        use pixelflow_search::runtime::tiles::traversal::Weights;
        use std::collections::BTreeSet;
        use std::sync::{Arc, Mutex};
        let seen = Arc::new(Mutex::new(BTreeSet::new()));
        let sink = seen.clone();
        let prior = pixelflow_codegen::platform_search_model()
            .clone()
            .observe(move |o| {
                sink.lock().unwrap().insert(o.site.row());
            });
        let mut frame = prior.clone();
        frame.traversal.frame = Weights::ZERO;
        let mut tile = prior.clone();
        tile.traversal.tile = Weights::ZERO;
        let taller = |m: &SearchModel| {
            m.reweighted([
                (("runs.height", "rows"), 0),
                (("runs.height", "threads"), 1),
            ])
            .unwrap()
        };
        let wide_frame = taller(&frame);
        let wide_tile = taller(&tile);
        let mut suite = Suite::new();
        let four = suite.four(0, [&frame, &wide_frame, &tile, &wide_tile], 13, 4);
        assert_eq!(four.ids, [0, 0, 2, 3]);
        assert_eq!(four.changed, [0; 4]);
        assert!(four.medians(4).is_some());
        let log = seen.lock().unwrap();
        for row in [
            "traversal.frame",
            "traversal.tile",
            "runs.height",
            "costs.extraction.ready",
        ] {
            assert!(log.contains(row), "missing {row} in {log:?}");
        }
    }

    #[test]
    #[ignore = "requires live Metal device"]
    fn real_run_height_pairs() {
        let base = pixelflow_codegen::platform_search_model().clone();
        let taller = base
            .reweighted([
                (("runs.height", "rows"), 0),
                (("runs.height", "threads"), 1),
            ])
            .unwrap();
        let mut suite = Suite::new();
        for i in 0..suite.len() {
            let p = suite.pair(i, [&base, &taller], i as u64, 5);
            assert!(!p.identical, "{} did not change heights", suite.name(i));
            assert_eq!(p.changed_outputs, 0);
            assert!(
                p.samples
                    .iter()
                    .all(|s| s.len() == 5 && s.iter().all(|n| *n > 0. && n.is_finite()))
            );
            eprintln!("{} GPU ns/output {:?}", suite.name(i), p.samples);
            let equal = suite.pair(i, [&base, &base], 0, 1);
            assert!(equal.identical && equal.samples.iter().all(Vec::is_empty));
        }
    }
}
