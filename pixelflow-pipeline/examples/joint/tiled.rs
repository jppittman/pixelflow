//! Single-worker, full-image dispatch. Measure the selected native program,
//! including private quotient arguments, global pixel origins and all calls.
use super::Pair;
use pixelflow_codegen::{
    emit::{CompiledKernel, compile_rows_with_schedule},
    jit_cache::DEFAULT_BAND_ROWS,
    jit_cache::FrameImages,
};
use pixelflow_ir::{Kernel, LatticeShape};
use pixelflow_pipeline::jit_bench::lattice::Comparison;
use pixelflow_search::{
    egraph::decision::SearchModel,
    runtime::tiles::{PixelCost, TilePlan, pixel_tile_with_search},
};
use std::time::Instant;

// The same target policy as jit_cache::Cpu. Search has already counted
// operations at their actual frequencies with the supplied target prices.
struct Cpu;
impl PixelCost for Cpu {
    fn frame_cost(&self, plan: &TilePlan) -> u128 {
        plan.cost
    }
    fn tile_cost(&self, plan: &TilePlan) -> Option<u128> {
        Some(plan.cost)
    }
}

const WIDTH: usize = 96;
const HEIGHT: usize = 64;
const EXTENT: [u32; 2] = [WIDTH as u32, HEIGHT as u32];
const PIXELS: usize = WIDTH * HEIGHT;

struct Dispatch {
    code: CompiledKernel,
    step: [usize; 2],
    axes: Vec<usize>,
}

impl Dispatch {
    fn compile(field: &Kernel, model: &SearchModel) -> Self {
        let slots = &field.link_signature().expanded;
        assert!(
            slots.uniforms.is_empty() && slots.buffers.is_empty(),
            "expected a closed field"
        );
        let selected = pixel_tile_with_search(&Cpu, field.term(), EXTENT, model)
            .expect("native traversal search");
        let Some(plan) = selected else {
            return Self {
                code: compile_rows_with_schedule(field, LatticeShape::new(EXTENT), model)
                    .expect("native full-frame rows")
                    .code,
                step: [WIDTH, HEIGHT],
                axes: Vec::new(),
            };
        };
        assert!(plan.arena.buffers().is_empty());
        assert_eq!(plan.axes.len(), plan.arena.uniforms().len());
        assert!((1..=2).contains(&plan.axes.len()) && plan.axes.iter().all(|&a| a < 2));
        let mut tile = plan.tile;
        // As in jit_cache::extract_tile, a vertical strip can be split into
        // bands without changing a quotient variable.
        if !plan.axes.contains(&1) {
            tile[1] = tile[1].min(DEFAULT_BAND_ROWS);
        }
        let step = tile.map(|v| v as usize);
        assert!(
            !step.contains(&0) && WIDTH.is_multiple_of(step[0]) && HEIGHT.is_multiple_of(step[1])
        );
        let code = FrameImages::new(Some(model))
            .profile_extracted(plan.arena.term(plan.root), LatticeShape::new(tile))
            .expect("native tile emission")
            .code;
        Self {
            code,
            step,
            axes: plan.axes,
        }
    }

    fn render(&self, out: &mut [f32; PIXELS]) {
        let [w, h] = self.step;
        let mut block = [0.0_f32; 2];
        for y in (0..HEIGHT).step_by(h) {
            for x in (0..WIDTH).step_by(w) {
                let indices = [x / w, y / h];
                for (slot, &axis) in self.axes.iter().enumerate() {
                    block[slot] = indices[axis] as f32;
                }
                let origin = [x as f32 + 0.5, y as f32 + 0.5];
                let ctx = [block.as_ptr(), origin.as_ptr()];
                // SAFETY: compilation rejected all external slots and checked
                // the private prefix and exact partition of this pixel buffer.
                // One call writes w by h pixels at full-frame pitch.
                unsafe {
                    self.code
                        .call(ctx.as_ptr(), out.as_mut_ptr().add(y * WIDTH + x), WIDTH);
                }
            }
        }
    }

    fn elapsed(&self, out: &mut [f32; PIXELS], reps: usize) -> u128 {
        let start = Instant::now();
        for _ in 0..reps {
            self.render(out);
        }
        let ns = start.elapsed().as_nanos();
        std::hint::black_box(out);
        ns
    }
}

pub struct Suite {
    cases: Vec<(&'static str, Kernel)>,
}

impl Suite {
    // Compile a packed consumer with certified alternatives through the
    // ordinary row entry. Scalar-only training inputs never price lane routing.
    pub fn routing() -> Self {
        use pixelflow_graphics::{Rgba8, colors::Rgba, unit::Unit};
        let x = Kernel::x().mul(&Kernel::constant(1. / 128.));
        let y = Kernel::y().mul(&Kernel::constant(1. / 256.));
        let ramp = Unit::smooth_coverage(x.add(&y));
        let pixels = Rgba::new(ramp, 0., 0., 1.).packed_for::<Rgba8>();
        Self {
            cases: vec![("routing/coverage", pixels)],
        }
    }

    pub fn new() -> Self {
        let (x, y) = (Kernel::x(), Kernel::y());
        let c = Kernel::constant;
        let cell_x = x.mul(&c(0.0625)).floor();
        let cell_y = y.mul(&c(0.125)).floor();
        let pattern = cell_x.mul(&c(13.)).add(&cell_y.mul(&c(7.)));
        let offset = x.sub(&cell_x.mul(&c(16.))).add(&y.sub(&cell_y.mul(&c(8.))));
        let cases = vec![
            ("pixels/cell_shading", pattern.sin().mul(&offset)),
            ("pixels/ribbed_columns", cell_x.cos().mul(&y).add(&x)),
            ("pixels/terraces", cell_y.sin().mul(&x).sub(&y)),
        ];
        Self { cases }
    }

    pub fn len(&self) -> usize {
        self.cases.len()
    }

    pub(super) fn query(&self, i: usize) -> [u64; 8] {
        pixelflow_pipeline::dag_query::query(self.cases[i].1.term())
    }
    pub fn name(&self, i: usize) -> &str {
        self.cases[i].0
    }

    pub fn four(
        &mut self,
        i: usize,
        models: [&SearchModel; 4],
        seed: u64,
        rounds: usize,
    ) -> super::factorial::Table {
        let arms = models.map(|m| Dispatch::compile(&self.cases[i].1, m));
        let ids = super::factorial::classes(&arms, |a, b| {
            a.step == b.step && a.axes == b.axes && a.code.as_bytes() == b.code.as_bytes()
        });
        let mut buffers = [(); 4].map(|_| vec![f32::NAN; PIXELS]);
        for (b, arm) in buffers.iter_mut().zip(&arms) {
            arm.render(b.as_mut_slice().try_into().unwrap());
        }
        let changed =
            std::array::from_fn(|j| Comparison::between(&buffers[0], &buffers[j]).changed_outputs);
        let mut out = [f32::NAN; PIXELS];
        let mut reps = 2;
        while arms[0].elapsed(&mut out, reps) < 300_000 && reps < 4096 {
            reps *= 2;
        }
        super::factorial::Table::profile(ids, changed, seed, rounds, |j| {
            arms[j].elapsed(&mut out, reps) as f64 / (reps * PIXELS) as f64
        })
    }
    pub fn pair(&mut self, i: usize, models: [&SearchModel; 2], seed: u64, rounds: usize) -> Pair {
        assert!(rounds >= 4, "incomplete benchmark window");
        let (name, field) = &self.cases[i];
        let arms = models.map(|model| Dispatch::compile(field, model));
        let [a, b] = &arms;
        let identical =
            a.step == b.step && a.axes == b.axes && a.code.as_bytes() == b.code.as_bytes();
        let [mut reference, mut out] = [[f32::NAN; PIXELS]; 2];
        a.render(&mut reference);
        b.render(&mut out);
        let comparison = Comparison::between(&reference, &out);
        let changed_outputs = comparison.changed_outputs;
        let nonfinite = reference.iter().filter(|v| !v.is_finite()).count();
        if nonfinite != 0 || comparison.nonfinite_mismatches != 0 {
            eprintln!(
                "{name} seed={seed} source_nonfinite={nonfinite} nonfinite_mismatches={}",
                comparison.nonfinite_mismatches
            );
        }
        if identical {
            assert_eq!(changed_outputs, 0, "identical grid programs disagree");
            return Pair {
                identical,
                changed_outputs,
                samples: [vec![], vec![]],
            };
        }
        // Calibrate on the incumbent, then counterbalance adjacent round
        // pairs. Each observation includes the same number of full frames.
        let mut reps = 2;
        while a.elapsed(&mut out, reps) < 300_000 && reps < 4096 {
            reps *= 2;
        }
        let mut samples = [(); 2].map(|_| Vec::with_capacity(rounds));
        for round in 0..rounds {
            let first = (seed as usize ^ round) & 1;
            for arm in [first, 1 - first] {
                let ns = arms[arm].elapsed(&mut out, reps);
                assert!(ns > 0, "invalid frame time");
                samples[arm].push(ns as f64 / (reps * PIXELS) as f64);
            }
        }
        Pair {
            samples,
            identical,
            changed_outputs,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_search::runtime::tiles::traversal::Weights;

    #[test]
    fn a_frame_and_all_its_tiles_cover_the_same_pixel_centers() {
        let mut suite = Suite::new();
        let mut frame = pixelflow_codegen::platform_search_model().clone();
        frame.traversal.frame = Weights::ZERO;
        let mut tile = pixelflow_codegen::platform_search_model().clone();
        tile.traversal.tile = Weights::ZERO;
        for i in 0..suite.len() {
            let pair = suite.pair(i, [&frame, &tile], 19, 4);
            assert!(
                !pair.identical,
                "{} did not change traversal",
                suite.name(i)
            );
            assert_eq!(pair.changed_outputs, 0, "{}", suite.name(i));
            assert!(pair.samples.iter().all(|s| s.len() == 4));
            let replay = suite.pair(i, [&tile, &tile], 20, 4);
            assert!(replay.identical && replay.samples.iter().all(Vec::is_empty));
        }
    }
}
