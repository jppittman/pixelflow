//! Training on closed scalar expressions. Every intervention starts with a
//! fresh graph, keeps the caller's argument order and reaches native emission.

use super::Pair;
use pixelflow_ir::{Kernel, LatticeShape, Monoid, Uniform};
use pixelflow_pipeline::{
    collapse_bench::corpus, global_refinement::ProductionBaseline, jit_bench::BenchSession,
    shader_bench::named_kernel,
};
use pixelflow_search::egraph::decision::SearchModel;

#[expect(
    dead_code,
    reason = "the shared fixture also defines evaluation-only shaders, which training must exclude"
)]
#[path = "../support/lattice_fixtures.rs"]
mod fixtures;

pub(super) const SHAPE: LatticeShape = LatticeShape::new([64, 64]);

/// Vary the number of shared distances feeding both a mask and a color.
fn waves(count: usize) -> Kernel {
    let time = Uniform::new(0.375).kernel();
    let k = Kernel::constant;
    let x = Kernel::x();
    let y = Kernel::y();
    (0..count).fold(k(0.0), |sum, j| {
        let dx = x.sub(&k(((17 * j + 9) % 64) as f32));
        let dy = y.sub(&k(((7 * j + 23) % 64) as f32));
        let r = dx.hypot(&dy);
        let phase = r.mul(&k(0.35)).add(&time);
        let wave = phase.sin().div(&r.add(&k(1.0)));
        sum.add(&r.lt(&k(24.0)).select(wave, k(0.0)))
    })
}

enum Distance {
    Single,
    Nested,
}

/// Bounded by a caller argument. A nested loop also keeps the outer
/// lane live across the inner accumulation.
fn weighted_distance(shape: Distance) -> Kernel {
    let bound = Uniform::new(9.0).kernel();
    let k = Kernel::constant;
    Kernel::over_values(Monoid::SUM, &k(0.0), &bound, |i| {
        let dx = Kernel::x().sub(&i.mul(&k(3.5)));
        let sample = |j: &Kernel| {
            let dy = Kernel::y().sub(&j.mul(&k(7.25)));
            dx.mul(&dx).add(&dy.mul(&dy)).add(&k(1.0)).sqrt().recip()
        };
        if matches!(shape, Distance::Nested) {
            Kernel::sum_over(5, sample)
        } else {
            sample(i)
        }
    })
}

fn row_chain() -> Kernel {
    (0..40).fold(Kernel::x(), |sum, i| {
        let scale = Kernel::y().add(&Kernel::constant(i as f32 + 1.5)).sqrt();
        sum.mul(&scale).add(&Kernel::x()).sqrt()
    })
}

pub struct Suite {
    cases: Vec<(String, Kernel)>,
    clock: BenchSession,
}

impl Suite {
    pub fn new() -> Self {
        // Keep the list explicit. The ShaderToy and evaluation catalogues
        // are reserved. Hot/cold copies of a pressure case coincide at 64².
        let mut cases = vec![
            (
                "train_branching_cells".into(),
                fixtures::train_branching_cells(),
            ),
            ("row_chain".into(), row_chain()),
            ("waves_3".into(), waves(3)),
            (
                "weighted_distance".into(),
                weighted_distance(Distance::Single),
            ),
        ];
        for name in ["swirl", "circle_sdf", "poly", "redundant"] {
            let field =
                named_kernel(name).unwrap_or_else(|| panic!("missing training shader {name}"));
            cases.push((name.into(), field));
        }
        let mut pressure = corpus::synthetic();
        for name in [
            "anchored08x24",
            "wide032",
            "invariant16_hot",
            "anchored16x64",
            "invariant48_hot",
        ] {
            let index = pressure
                .iter()
                .position(|c| c.name == name)
                .unwrap_or_else(|| panic!("missing pressure case {name}"));
            let case = pressure.swap_remove(index);
            cases.push((case.name, Kernel::from_parts(case.arena, case.root)));
        }
        cases.push(("waves_8".into(), waves(8)));
        cases.push((
            "nested_distance".into(),
            weighted_distance(Distance::Nested),
        ));
        for (name, case) in &cases {
            assert!(
                !case.root().names_a_kernel(),
                "non-flat training case {name}"
            );
            assert!(
                case.buffers().is_empty(),
                "unbound training buffers for {name}"
            );
        }
        Self {
            cases,
            clock: super::calibrated(),
        }
    }

    pub fn len(&self) -> usize {
        self.cases.len()
    }

    pub(super) fn query(&self, i: usize) -> [u64; 8] {
        pixelflow_pipeline::dag_query::query(self.cases[i].1.term())
    }
    pub fn name(&self, i: usize) -> &str {
        &self.cases[i].0
    }

    fn select<'m, const N: usize>(
        &self,
        i: usize,
        models: [&'m SearchModel; N],
    ) -> [(
        pixelflow_ir::ExprArena,
        pixelflow_ir::ExprId,
        &'m SearchModel,
    ); N] {
        let (name, case) = &self.cases[i];
        models.map(|model| {
            let result = ProductionBaseline::measure_with_search(case.term(), SHAPE, model)
                .unwrap_or_else(|e| panic!("training selection failed for {name}: {e:?}"));
            (result.arena, result.root, model)
        })
    }
    pub fn four(
        &mut self,
        i: usize,
        models: [&SearchModel; 4],
        seed: u64,
        rounds: usize,
    ) -> super::factorial::Table {
        let selected = self.select(i, models);
        let name = self.name(i).to_owned();
        measure_four(&mut self.clock, &name, selected, seed, rounds)
    }
    pub fn pair(&mut self, i: usize, models: [&SearchModel; 2], seed: u64, rounds: usize) -> Pair {
        let selected = self.select(i, models);
        let name = self.name(i).to_owned();
        measure(&mut self.clock, &name, selected, seed, rounds)
    }
}

pub(super) fn measure_four(
    clock: &mut BenchSession,
    name: &str,
    selected: [(pixelflow_ir::ExprArena, pixelflow_ir::ExprId, &SearchModel); 4],
    seed: u64,
    rounds: usize,
) -> super::factorial::Table {
    let run = clock
        .interleave_selected(
            selected.each_ref().map(|(a, r, m)| (a, *r, *m)),
            pixelflow_pipeline::jit_bench::lattice::Trial {
                shape: SHAPE,
                seed,
                rounds,
            },
        )
        .unwrap_or_else(|e| panic!("factorial failed for {name}: {e}"));
    super::factorial::Table::lattice(run)
}

pub(super) fn measure(
    clock: &mut BenchSession,
    name: &str,
    selected: [(pixelflow_ir::ExprArena, pixelflow_ir::ExprId, &SearchModel); 2],
    seed: u64,
    rounds: usize,
) -> Pair {
    let run = clock
        .interleave_selected(
            selected
                .each_ref()
                .map(|(arena, root, model)| (arena, *root, *model)),
            pixelflow_pipeline::jit_bench::lattice::Trial {
                shape: SHAPE,
                seed,
                rounds,
            },
        )
        .unwrap_or_else(|e| panic!("training measurement failed for {name}: {e}"));
    let [a, b] = run.timings.as_slice() else {
        panic!("expected two arms for {name}")
    };
    // Record numerical anomalies independently of the timing objective.
    if run.source_nonfinite != 0 || b.num.nonfinite_mismatches != 0 {
        eprintln!(
            "{name} seed={seed} source_nonfinite={} nonfinite_mismatches={}",
            run.source_nonfinite, b.num.nonfinite_mismatches
        );
    }
    let identical = b.identical_to == 0;
    let samples = [a, b].map(|arm| {
        assert_eq!(
            arm.samples.len(),
            if identical { 0 } else { rounds },
            "incomplete pair for {name}"
        );
        arm.samples.iter().map(|s| s.get()).collect()
    });
    Pair {
        samples,
        identical,
        changed_outputs: b.num.changed_outputs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_codegen::platform_search_model;
    use std::collections::BTreeSet;
    use std::sync::{Arc, Mutex};

    #[test]
    fn both_policies_reach_search_and_allocation_before_timing() {
        let mut suite = Suite::new();
        let i = (0..suite.len())
            .find(|&i| suite.name(i) == "row_chain")
            .unwrap();
        let seen = [(); 2].map(|_| Arc::new(Mutex::new(BTreeSet::new())));
        let stock = platform_search_model();
        let no_carry = stock
            .reweighted([(("allocation.vector_reserve", "fixed"), 32)])
            .expect("vector reserve");
        let [a, b] = [0, 1].map(|arm| {
            let rows = Arc::clone(&seen[arm]);
            [stock, &no_carry][arm].clone().observe(move |obs| {
                rows.lock().unwrap().insert(obs.site.row());
            })
        });
        let pair = suite.pair(i, [&a, &b], 37, 4);
        assert!(!pair.identical);
        assert_eq!(pair.changed_outputs, 0);
        for samples in pair.samples {
            assert_eq!(samples.len(), 4);
            assert!(samples.iter().all(|x| x.is_finite() && *x > 0.0));
        }
        for rows in seen {
            let rows = rows.lock().unwrap();
            for prefix in ["exploration.", "costs.extraction.", "allocation."] {
                assert!(
                    rows.iter().any(|row| row.starts_with(prefix)),
                    "{prefix} absent from {rows:?}"
                );
            }
        }
    }

    #[test]
    fn every_training_case_replays_without_timing_identical_images() {
        let mut suite = Suite::new();
        let stock = platform_search_model();
        for i in 0..suite.len() {
            let pair = suite.pair(i, [stock, stock], i as u64, 4);
            assert!(
                pair.identical,
                "nondeterministic image for {}",
                suite.name(i)
            );
            assert_eq!(pair.changed_outputs, 0);
            assert!(pair.samples.iter().all(Vec::is_empty));
        }
    }
}
