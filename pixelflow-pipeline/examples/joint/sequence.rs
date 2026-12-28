//! Repeated-frame training cases. A sample pays for every selected producer
//! once and every residual on the full horizon. No compilation in the clock.
use super::Pair;
use pixelflow_codegen::emit::{CompileResult, compile_rows_with_schedule};
use pixelflow_core::lattice::materialize::{Plan, Reconstruction};
use pixelflow_ir::{Bindings, Kernel, LatticeShape, Uniform};
use pixelflow_search::egraph::decision::SearchModel;
use std::{num::NonZeroU32, time::Instant};
const SHAPE: [u32; 2] = [48, 32];
const FRAMES: u32 = 16;

struct Image {
    program: CompileResult,
    extent: [u32; 2],
    uniforms: Vec<f32>,
    // Bind producer indices in the emitted residual's own slot order.
    slots: Vec<usize>,
    out: Vec<f32>,
}
impl Image {
    fn new(k: &Kernel, extent: [u32; 2], slots: Vec<usize>, model: &SearchModel) -> Self {
        let abi = &k.link_signature().expanded;
        assert_eq!(slots.len(), abi.buffers.len());
        let program = compile_rows_with_schedule(k, LatticeShape::new(extent), model)
            .expect("sequence compilation");
        Self {
            program,
            extent,
            slots,
            uniforms: Bindings::new(&abi.uniforms)
                .values()
                .expect("sequence input")
                .to_vec(),
            out: vec![0.; (extent[0] * extent[1]) as usize],
        }
    }
    fn same(&self, b: &Self) -> bool {
        self.extent == b.extent
            && self.slots == b.slots
            && self
                .uniforms
                .iter()
                .map(|v| v.to_bits())
                .eq(b.uniforms.iter().map(|v| v.to_bits()))
            && self.program.code.as_bytes() == b.program.code.as_bytes()
    }
    fn eval(&mut self, producers: &[Image]) {
        let origin = [0.5_f32; 2];
        let mut bases = [std::ptr::null(); 16];
        assert!(self.slots.len() <= bases.len());
        for (j, &slot) in self.slots.iter().enumerate() {
            bases[j] = producers[slot].out.as_ptr();
        }
        // SAFETY: compilation and the default bindings use the same expanded
        // signature. Sequence::new checks each closed table's identity and
        // dimensions. No table aliases out. The pitch equals the full width.
        unsafe {
            self.program.code.call_tables(
                pixelflow_codegen::emit::CallContext {
                    tables: bases.as_ptr(),
                    uniforms: self.uniforms.as_ptr(),
                    origin: origin.as_ptr(),
                },
                self.out.as_mut_ptr(),
                self.extent[0] as usize,
            )
        }
    }
}

struct Sequence {
    producers: Vec<Image>,
    residual: Image,
}

/// Build the same authored expression for the structural query and each rollout.
fn field(which: usize) -> (Kernel, Uniform, Uniform) {
    let (x, y) = (Kernel::x(), Kernel::y());
    let a = Uniform::new(0.875);
    let t = Uniform::new(0.);
    let expensive = |u: Kernel| (0..12).fold(u, |v, _| v.sin());
    let xy = x.mul(&y).mul(&Kernel::constant(0.015625));

    let field = match which {
        0 | 1 => {
            let wave = expensive(xy.mul(&a.kernel()));
            if which == 0 {
                wave.add(&t.kernel())
            } else {
                wave.mul(&y.add(&t.kernel()))
                    .add(&expensive(x.mul(&a.kernel())))
            }
        }
        2 | 3 => {
            // Authorize a reconstruction only at this grid. The same
            // sampling positions hit its centers in every measured frame.
            let art = if which == 2 {
                expensive(xy)
            } else {
                xy.sin().cos()
            };
            art.at(x.add(&t.kernel()), &y)
        }
        4 | 5 => {
            let body = expensive(xy.add(&a.kernel())).by_ref();
            if which == 4 {
                body.add(&t.kernel())
            } else {
                body.at(&x, y.add(&t.kernel())).add(&body)
            }
        }
        _ => panic!("unknown repeated-frame training kernel"),
    };
    (field, t, a)
}

impl Sequence {
    fn new(which: usize, model: &SearchModel) -> Self {
        let frames = NonZeroU32::new(FRAMES).unwrap();
        let (field, t, a) = field(which);
        let (k, decisions) = match which {
            0 | 1 => {
                let p = Plan::with_search(&field, frames, model);
                // The two bindings rest at their declared values during this
                // sequence. The guard is checked before using the residual.
                match p.temporal_field(SHAPE, &[t, a]).expect("guarded plan") {
                    Some((guard, body)) => {
                        assert!(
                            guard
                                .matches(&[t.default_value().unwrap(), a.default_value().unwrap()])
                        );
                        Plan::with_search(&body, frames, model).deferred_pixels(SHAPE)
                    }
                    None => p.deferred_pixels(SHAPE),
                }
            }
            2 | 3 => Plan::repeated_with_search(
                &field,
                SHAPE,
                &[t],
                Reconstruction {
                    grid: SHAPE,
                    frames,
                },
                model,
            )
            .expect("repeated sampling plan"),
            4 | 5 => Plan::with_search(&field, frames, model).deferred_pixels(SHAPE),
            _ => panic!("unknown repeated-frame training kernel"),
        };
        let recipes = decisions.into_recipes();
        let slots = k
            .link_signature()
            .expanded
            .buffers
            .iter()
            .map(|decl| {
                let found: Vec<_> = recipes
                    .iter()
                    .enumerate()
                    .filter(|(_, (p, _, shape))| {
                        p.matches(decl) && *shape == [decl.width, decl.height]
                    })
                    .map(|(i, _)| i)
                    .collect();
                assert_eq!(found.len(), 1, "ambiguous or missing producer");
                found[0]
            })
            .collect();
        let producers = recipes
            .into_iter()
            .map(|(_, body, shape)| Image::new(&body, shape, vec![], model))
            .collect();
        Self {
            producers,
            residual: Image::new(&k, SHAPE, slots, model),
        }
    }
    fn same(&self, b: &Self) -> bool {
        self.residual.same(&b.residual)
            && self.producers.len() == b.producers.len()
            && self
                .producers
                .iter()
                .zip(&b.producers)
                .all(|(l, r)| l.same(r))
    }
    fn sample(&mut self) -> f64 {
        let now = Instant::now();
        for p in &mut self.producers {
            p.eval(&[]);
        }
        for _ in 0..FRAMES {
            self.residual.eval(&self.producers);
        }
        let ns = now.elapsed().as_nanos();
        assert!(ns > 0);
        ns as f64 / f64::from(FRAMES * SHAPE[0] * SHAPE[1])
    }
}
pub struct Suite;
const NAMES: [&str; 6] = [
    "sequence/rest",
    "sequence/two_planes",
    "sequence/warped",
    "sequence/light",
    "sequence/named",
    "sequence/twin",
];
impl Suite {
    pub fn len(&self) -> usize {
        NAMES.len()
    }
    pub(super) fn query(&self, i: usize) -> [u64; 8] {
        pixelflow_pipeline::dag_query::query(field(i).0.term())
    }
    pub fn name(&self, i: usize) -> &str {
        NAMES[i]
    }
    pub fn four(
        &mut self,
        i: usize,
        models: [&SearchModel; 4],
        seed: u64,
        rounds: usize,
    ) -> super::factorial::Table {
        let mut batch = models.map(|m| Sequence::new(i, m));
        for b in &mut batch {
            b.sample();
        }
        let ids = super::factorial::classes(&batch, Sequence::same);
        let changed = std::array::from_fn(|j| {
            batch[0]
                .residual
                .out
                .iter()
                .zip(&batch[j].residual.out)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count()
        });
        super::factorial::Table::profile(ids, changed, seed, rounds, |j| batch[j].sample())
    }
    pub fn pair(&mut self, i: usize, models: [&SearchModel; 2], seed: u64, rounds: usize) -> Pair {
        let mut batch = models.map(|m| Sequence::new(i, m));
        for b in &mut batch {
            b.sample();
        }
        let identical = batch[0].same(&batch[1]);
        let changed_outputs = batch[0]
            .residual
            .out
            .iter()
            .zip(&batch[1].residual.out)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let mut samples = [vec![], vec![]];
        if !identical {
            for j in 0..rounds {
                let first = (seed as usize ^ j) & 1;
                for arm in [first, 1 - first] {
                    samples[arm].push(batch[arm].sample());
                }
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
    use std::{
        collections::BTreeSet,
        sync::{Arc, Mutex},
    };

    #[test]
    fn complete_sequence_replicas_cover_bindings_and_cache_choices() {
        let seen = Arc::new(Mutex::new(BTreeSet::new()));
        let captured = Arc::clone(&seen);
        let policy = pixelflow_codegen::platform_search_model()
            .clone()
            .observe(move |o| {
                captured.lock().unwrap().insert(o.site.row());
            });
        let mut suite = Suite;
        for i in 0..suite.len() {
            let pair = suite.pair(i, [&policy, &policy], 444, 4);
            assert!(pair.identical);
            assert_eq!(pair.changed_outputs, 0);
        }
        let rows = seen.lock().unwrap();
        for name in [
            "calls.materialize",
            "calls.restore",
            "calls.linked",
            "temporal.budget",
            "temporal.offer",
            "temporal.skip",
            "temporal.activity",
            "temporal.repeat",
            "temporal.binding",
            "temporal.cut",
        ] {
            assert!(rows.contains(name), "missing {name}");
        }
    }
}
