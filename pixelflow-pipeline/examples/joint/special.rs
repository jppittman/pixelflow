//! Training-only native rows. Start with the authored expression, including
//! names and captures. The two arms share an ABI, extent and origin. Both
//! model observers stay attached through extraction, scheduling and emission.
use super::Pair;
use pixelflow_ir::{Kernel, LatticeShape, Monoid, Uniform};
use pixelflow_pipeline::{jit_bench::BenchSession, shader_bench::named_kernel};
use pixelflow_search::egraph::decision::SearchModel;

struct Case {
    name: &'static str,
    kernel: Kernel,
    shape: LatticeShape,
}

pub struct Suite {
    cases: Vec<Case>,
    session: BenchSession,
}

impl Suite {
    pub(super) fn probes() -> Self {
        use super::probes::*;
        let cases = [
            ("probe/reed", reed(), [64, 64]),
            ("probe/echoes", echoes(), [96, 48]),
            ("probe/aperture", aperture(), [80, 56]),
            ("probe/trellis", trellis(), [64, 64]),
            ("probe/bands", bands(), [80, 48]),
            ("probe/sheet", sheet(), [96, 64]),
        ]
        .into_iter()
        .map(|(name, kernel, extent)| Case {
            name,
            kernel,
            shape: LatticeShape::new(extent),
        })
        .collect();
        Self {
            cases,
            session: super::calibrated(),
        }
    }

    pub fn new() -> Self {
        // Both source shaders are from the original five training kernels.
        let swirl = named_kernel("swirl").expect("training swirl");
        let circle = named_kernel("circle_sdf").expect("training circle");
        let (x, y) = (Kernel::x(), Kernel::y());
        let c = Kernel::constant;
        let mut cases = Vec::new();
        let mut add = |name, kernel, extent| {
            cases.push(Case {
                name,
                kernel,
                shape: LatticeShape::new(extent),
            });
        };

        // Different captured phases, one structure. Preserve separate slots
        // even when the selected implementation shares a body.
        let phase = |bias| x.add(&Uniform::new(bias).kernel()).sin().by_ref();
        add(
            "rows/captured_phases",
            phase(0.25).mul(&y).add(&phase(0.75)),
            [96, 32],
        );
        let u = x.mul(&c(0.03125));
        let v = y.mul(&c(0.03125));
        let texture = swirl.by_ref();
        let warped = texture.at(u.add(&v.sin()), &v);
        add(
            "rows/warped_swirl",
            warped.add(&texture.at(&v, &u)),
            [64, 48],
        );
        let ring = circle.by_ref();
        let shell = ring.abs().sub(&c(0.125)).by_ref();
        add(
            "rows/nested_ring",
            Kernel::sum_over(8, |i| shell.mul(i).add(&ring)),
            [64, 32],
        );

        // A literal domain admits the product vocabulary. A uniform count
        // exercises dynamic bounds and counter placement on the ordinary path.
        let sample = |i: &Kernel| {
            let dx = x.sub(i);
            dx.mul(&dx).add(&y.mul(&y)).sqrt()
        };
        add("rows/min_distance", Kernel::min_over(48, sample), [64, 24]);
        let count = Uniform::new(13.).kernel();
        add(
            "rows/distance_sum",
            Kernel::over_values(Monoid::SUM, &c(0.), &count, sample),
            [64, 24],
        );

        // Equal masks with independent arithmetic. Both arms contribute
        // to the image at the measured extent.
        let mask = x.lt(&y);
        let a = mask.select(x.sin(), x.cos());
        let b = mask.select(y.cos(), y.sin());
        add("rows/guarded_waves", a.mul(&b), [64, 64]);
        let distance = x.mul(&x).add(&y.mul(&y)).sqrt();
        add(
            "rows/guard_chain",
            x.lt(&c(16.))
                .select(distance.neg(), y.lt(&c(32.)).select(distance.sin(), 0.)),
            [64, 64],
        );
        // Distinct offsets preserve independent producers across the sweep
        // and cross the largest exploration tier's class-count threshold.
        let circles: Vec<_> = (0..9)
            .map(|i| {
                let dx = x.sub(&c(8. + 6. * i as f32));
                let dy = y.sub(&c(8. + 5. * ((i * 5) % 9) as f32));
                dx.mul(&dx).add(&dy.mul(&dy)).sqrt()
            })
            .collect();
        add(
            "rows/circle_field",
            circles
                .into_iter()
                .reduce(|a, b| a.min(&b))
                .expect("circle field"),
            [64, 64],
        );
        Self {
            cases,
            session: super::calibrated(),
        }
    }

    pub fn len(&self) -> usize {
        self.cases.len()
    }

    pub(super) fn query(&self, i: usize) -> [u64; 8] {
        pixelflow_pipeline::dag_query::query(self.cases[i].kernel.term())
    }
    pub fn name(&self, i: usize) -> &str {
        self.cases[i].name
    }

    pub fn four(
        &mut self,
        i: usize,
        models: [&SearchModel; 4],
        seed: u64,
        rounds: usize,
    ) -> super::factorial::Table {
        let case = &self.cases[i];
        let run = self
            .session
            .interleave_rows(
                &case.kernel,
                models,
                pixelflow_pipeline::jit_bench::lattice::Trial {
                    shape: case.shape,
                    seed,
                    rounds,
                },
            )
            .unwrap_or_else(|e| panic!("factorial failed for {}: {e}", case.name));
        super::factorial::Table::lattice(run)
    }
    pub fn pair(&mut self, i: usize, models: [&SearchModel; 2], seed: u64, rounds: usize) -> Pair {
        let case = &self.cases[i];
        let run = self
            .session
            .interleave_rows(
                &case.kernel,
                models,
                pixelflow_pipeline::jit_bench::lattice::Trial {
                    shape: case.shape,
                    seed,
                    rounds,
                },
            )
            .unwrap_or_else(|e| panic!("{}: native row pair failed: {e:?}", case.name));
        let [base, trial] = run.timings.as_slice() else {
            panic!("{}: expected exactly two row images", case.name);
        };
        if run.source_nonfinite != 0 || trial.num.nonfinite_mismatches != 0 {
            eprintln!(
                "{} seed={seed} source_nonfinite={} nonfinite_mismatches={}",
                case.name, run.source_nonfinite, trial.num.nonfinite_mismatches
            );
        }
        let identical = trial.identical_to == 0;
        let samples = [base, trial].map(|arm| {
            assert_eq!(arm.samples.len(), if identical { 0 } else { rounds });
            arm.samples
                .iter()
                .map(|ns| {
                    let value = ns.get();
                    assert!(value > 0. && value.is_finite(), "invalid row timing");
                    value
                })
                .collect()
        });
        Pair {
            samples,
            identical,
            changed_outputs: trial.num.changed_outputs,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::sync::{Arc, Mutex};

    #[test]
    fn named_rows_reach_both_observers_and_skip_replicas() {
        let mut suite = Suite::new();
        let case = (0..suite.len())
            .find(|&i| suite.name(i) == "rows/captured_phases")
            .expect("capture case");
        let seen = [(); 2].map(|_| Arc::new(Mutex::new(BTreeSet::new())));
        let models = seen.each_ref().map(|log| {
            let log = Arc::clone(log);
            pixelflow_codegen::platform_search_model()
                .clone()
                .with_scheduler(|batch| batch.iter().map(|row| row.score).collect())
                .observe(move |row| {
                    log.lock()
                        .expect("row observer poisoned")
                        .insert(row.site.row());
                })
        });
        let pair = suite.pair(case, models.each_ref(), 71, 4);
        assert!(pair.identical && pair.samples.iter().all(Vec::is_empty));
        assert_eq!(pair.changed_outputs, 0);
        for log in seen {
            let seen = log.lock().expect("row observer poisoned");
            for row in [
                "calls.open",
                "costs.extraction.ready",
                "allocation.vector_reserve",
            ] {
                assert!(seen.contains(row), "missing {row}: {seen:?}");
            }
            if seen.contains("boundary.invoke") {
                assert!(seen.contains("boundary.template") && seen.contains("boundary.separate"));
            }
        }
    }
}
