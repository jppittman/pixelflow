//! Exercise the deployed CPU frame plan, including demand, binding, producer
//! execution and the packed residual. There is no special benchmark lowering.
use super::{Pair, factorial};
use pixelflow_core::Lattice;
use pixelflow_graphics::{
    PlatformPixel,
    colors::Rgba,
    render::{
        Frame,
        scene::{CpuScene, SceneProgram, cpu_scene_kernel},
    },
};
use pixelflow_ir::{Kernel, Uniform};
use pixelflow_search::egraph::decision::SearchModel;
use std::time::Instant;

mod big;
pub mod local;

const SHAPE: [u32; 2] = [64, 32];
const VALUES: [f32; 4] = [-0.125, 0.25, 0.5, 0.75];
const CASES: [&str; 4] = ["frame/orbit", "frame/masked", "frame/named", "frame/twin"];

fn scene(which: usize) -> (Rgba, Uniform) {
    if which >= CASES.len() {
        return big::scene(which - CASES.len());
    }
    let t = Uniform::new(0.);
    let u = t.kernel();
    let x = Kernel::x();
    let y = Kernel::y();
    let nearest = |axis: &Kernel, n| {
        Kernel::min_over(n, |i| {
            let a = i.add(&u);
            let b = a.mul(&a).add(&a);
            let d = axis.sub(&b.mul(&b));
            d.mul(&d).add(&y)
        })
    };
    let q = nearest(&x, 8);
    let f = match which {
        0 => q,
        1 => u.lt(&Kernel::constant(0.375)).select(q, x.add(&y)),
        2 => {
            let q = q.by_ref();
            q.add(&q.at(x.add(&u), &y))
        }
        3 => q.add(&nearest(&y, 5)),
        _ => panic!("unknown frame input"),
    };
    let channel = f.mul(&Kernel::constant(1. / 128.));
    (Rgba::new(channel, 0.25, 0.5, 1.), t)
}

/// Preserve boundaries between producers, variants and bands. Equal residual
/// bytes alone do not establish that the same work ran at bind time.
#[derive(PartialEq)]
struct Variant {
    slots: Vec<usize>,
    sizes: (usize, usize),
    layout: pixelflow_core::lattice::materialize::TableLayout,
    indices: Vec<Vec<u8>>,
    planes: Vec<Vec<u8>>,
    residual: Vec<Vec<u8>>,
}
struct Run {
    program: CpuScene<1>,
    guard: Option<(usize, [bool; VALUES.len()])>,
    variants: Vec<Variant>,
    frames: [Frame<PlatformPixel>; VALUES.len()],
}

impl Run {
    fn new(i: usize, model: &SearchModel) -> Self {
        Self::at(i, model, SHAPE)
    }
    fn at(i: usize, model: &SearchModel, shape: [u32; 2]) -> Self {
        let (color, t) = scene(i);
        let program = CpuScene::compile_with_search(
            &Lattice::new(shape),
            pixelflow_graphics::render::scene::CpuField {
                color: &color,
                params: [t],
                sampling: None,
            },
            model,
        )
        .expect("CPU training scene");
        Self::ready_at(program, t, shape)
    }

    fn ready(program: CpuScene<1>, t: Uniform) -> Self {
        Self::ready_at(program, t, SHAPE)
    }
    fn ready_at(program: CpuScene<1>, t: Uniform, shape: [u32; 2]) -> Self {
        let guard = program
            .guard()
            .map(|g| (g.slot(), VALUES.map(|x| g.matches(&[x]))));
        let variants = program
            .variants()
            .map(|(body, tables, slots)| Variant {
                slots: slots.to_vec(),
                sizes: tables.size(),
                layout: tables.layout(body, &[t]),
                indices: tables
                    .resident_entries()
                    .map(|c| c.as_bytes().to_vec())
                    .collect(),
                planes: body
                    .plane_entries()
                    .map(|c| c.as_bytes().to_vec())
                    .collect(),
                residual: body
                    .resident_entries()
                    .map(|c| c.as_bytes().to_vec())
                    .collect(),
            })
            .collect::<Vec<_>>();
        assert!(!variants.is_empty() && variants.iter().all(|v| !v.residual.is_empty()));
        let mut result = Self {
            program,
            guard,
            variants,
            frames: std::array::from_fn(|_| Frame::new(shape[0], shape[1])),
        };
        result.sample();
        result
    }
    fn same(&self, rhs: &Self) -> bool {
        self.guard == rhs.guard && self.variants == rhs.variants && self.diff(rhs) == 0
    }
    fn diff(&self, rhs: &Self) -> usize {
        assert_eq!(self.frames[0].data.len(), rhs.frames[0].data.len());
        self.frames
            .iter()
            .zip(&rhs.frames)
            .map(|(a, b)| {
                a.data
                    .iter()
                    .zip(&b.data)
                    .filter(|(x, y)| x.0 != y.0)
                    .count()
            })
            .sum()
    }
    fn sample(&mut self) -> f64 {
        let now = Instant::now();
        for (frame, x) in self.frames.iter_mut().zip(VALUES) {
            self.program.bind([x]).render(frame, 1);
        }
        let elapsed = now.elapsed().as_nanos();
        assert!(elapsed > 0);
        elapsed as f64 / (VALUES.len() as f64 * self.frames[0].data.len() as f64)
    }
}

pub struct Suite {
    names: &'static [&'static str],
    first: usize,
    shape: [u32; 2],
}
impl Suite {
    pub const REGULAR: Self = Self {
        names: &CASES,
        first: 0,
        shape: SHAPE,
    };
    // Four full bands and one half band exercise both legal covers. Keep
    // this separate so the v1 measurements retain their case order.
    pub const BAND: Self = Self {
        names: &["band/lanterns"],
        first: CASES.len(),
        shape: [64, 36],
    };
    pub fn len(&self) -> usize {
        self.names.len()
    }
    pub fn name(&self, i: usize) -> &str {
        self.names[i]
    }
    fn index(&self, i: usize) -> usize {
        assert!(i < self.len(), "unknown scene in training suite");
        self.first + i
    }
    fn run(&self, i: usize, model: &SearchModel) -> Run {
        Run::at(self.index(i), model, self.shape)
    }
    pub(super) fn query(&self, i: usize) -> [u64; 8] {
        pixelflow_pipeline::dag_query::query(cpu_scene_kernel(&scene(self.index(i)).0).term())
    }
    pub fn pair(&mut self, i: usize, m: [&SearchModel; 2], seed: u64, rounds: usize) -> Pair {
        let mut arms = m.map(|model| self.run(i, model));
        let identical = arms[0].same(&arms[1]);
        let changed_outputs = arms[0].diff(&arms[1]);
        let mut samples = [vec![], vec![]];
        if !identical {
            for r in 0..rounds {
                let start = (seed as usize ^ r) & 1;
                for k in [start, 1 - start] {
                    samples[k].push(arms[k].sample());
                }
            }
        }
        Pair {
            samples,
            identical,
            changed_outputs,
        }
    }
    pub fn four(
        &mut self,
        i: usize,
        m: [&SearchModel; 4],
        seed: u64,
        rounds: usize,
    ) -> factorial::Table {
        let mut arms = m.map(|model| self.run(i, model));
        let ids = factorial::classes(&arms, Run::same);
        let changed = std::array::from_fn(|k| arms[0].diff(&arms[k]));
        factorial::Table::profile(ids, changed, seed, rounds, |k| arms[k].sample())
    }
}

/// Verify the actual scene entry against the same checkpoint bound explicitly.
/// The deployment path must use the same query, binding layout and code.
pub fn verify_policy(path: &std::path::Path) {
    use pixelflow_graphics::render::scene::SceneLattice;
    use pixelflow_pipeline::dag_attention::{Policy, learned_frame_prior};
    let configured = std::env::var_os("PF_FRAME_POLICY")
        .expect("set PF_FRAME_POLICY for the deployed scene probe");
    assert_eq!(
        std::fs::canonicalize(configured).unwrap(),
        path.canonicalize().unwrap(),
        "different policy paths"
    );
    let policy = Policy::load(path);
    for (i, &name) in CASES.iter().enumerate() {
        let (color, t) = scene(i);
        let source = cpu_scene_kernel(&color);
        let model = policy.frame_model(source.term());
        let choices = policy.choices(source.term());
        let prior = Run::new(i, learned_frame_prior());
        let trial = Run::new(i, &model);
        let deployed = Run::ready(
            Lattice::new(SHAPE)
                .compile_scene(&color, [t])
                .expect("deployment"),
            t,
        );
        assert!(
            trial.same(&deployed),
            "trainer/deployment mismatch on {name}"
        );
        let sizes = |r: &Run| r.variants.iter().map(|v| v.sizes).collect::<Vec<_>>();
        println!(
            "{}",
            serde_json::json!({"case":name,"choices":choices,
            "wires":model.interaction_count(),"prior_tables":sizes(&prior),"tables":sizes(&trial),
            "same_as_prior":prior.same(&trial),"changed_outputs":prior.diff(&trial),"matches_deployment":true})
        );
    }
}

/// Recheck a frozen selector in the initial and final compiler contexts.
/// Timings include rebind and render. Keep even duplicate arms so execution
/// order is balanced when a row is inactive or its effects cancel.
pub fn ablate(path: &std::path::Path, row: &str, seed: usize) {
    use pixelflow_pipeline::dag_attention::{Policy, budget};
    let full = Policy::load(path);
    assert!(
        full.fixed_caps && !budget(row),
        "require a fixed-budget decision"
    );
    let selected = *full.columns.get(row).expect("unknown row");
    let mut rest = full.clone();
    *rest.columns.get_mut(row).unwrap() = Default::default();
    let mut base = rest.clone();
    for c in base.columns.values_mut() {
        *c = Default::default();
    }
    let mut only = base.clone();
    *only.columns.get_mut(row).unwrap() = selected;
    let policies = [base, only, rest, full];
    // Each arm follows every other arm once over four rounds.
    let order = [0, 1, 3, 2];
    for (i, name) in CASES.iter().enumerate() {
        let root = cpu_scene_kernel(&scene(i).0);
        let mut arms = std::array::from_fn(|j| {
            let k = (j + (seed % 4)) % 4;
            Run::new(i, &policies[k].frame_model(root.term()))
        });
        arms.rotate_right(seed % 4);
        let ids = factorial::classes(&arms, Run::same);
        let changed = arms.each_ref().map(|a| arms[0].diff(a));
        let sizes = arms
            .each_ref()
            .map(|a| a.variants.iter().map(|v| v.sizes).collect::<Vec<_>>());
        let mut samples: [Vec<f64>; 4] = Default::default();
        for round in 0..64 {
            for pos in order {
                let k = (seed % 4 + round + pos) % 4;
                samples[k].push(arms[k].sample());
            }
        }
        println!(
            "{}",
            serde_json::json!({"case":name,"row":row,"seed":seed,
            "arms":["base","only","rest","full"],"ids":ids,"changed_outputs":changed,
            "tables":sizes,"ns_per_pixel":samples})
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_pipeline::dag_attention::{Policy, support};
    use std::sync::{Arc, Mutex};
    #[test]
    fn training_band_price_changes_retained_native_entries() {
        use super::super::train::traced;
        let run = |price| {
            let seen = Arc::new(Mutex::new(Default::default()));
            let model = pixelflow_codegen::dag_attention::learned_frame_prior()
                .reweighted([(("bands.cover", "bytes"), price)])
                .unwrap();
            let result = Suite::BAND.run(0, &traced(model, seen.clone()));
            assert!(seen.lock().unwrap()["bands.cover"] > 0);
            result
        };
        let full = run(0);
        let short = run(1);
        assert_eq!(full.variants.len(), short.variants.len());
        assert!(
            full.variants
                .iter()
                .zip(&short.variants)
                .any(|(a, b)| a.residual.len() > b.residual.len())
        );
    }

    #[test]
    fn local_price_changes_only_the_selected_fold_projection() {
        use pixelflow_codegen::dag_attention::{
            budget, learned_frame_prior,
            local::{Gate, Key, Local},
        };
        let stock = learned_frame_prior().coefficients();
        let mut alt = stock.clone();
        for (key, v) in &mut alt {
            if !budget(key.0) && key.0 != "calls.materialize" {
                *v ^= 1;
            }
        }
        alt.insert(("calls.materialize", "residual"), 1_000_000);
        let mut p = Local {
            local_revision: 1,
            applications: 768.try_into().unwrap(),
            template: Policy::new(&stock, &alt).with_frame_prior(),
            gates: vec![],
        };
        // Both folds can tabulate the center at i or the squared distance
        // at (x, i). Distinct trip counts identify each choice in the layout.
        let build = |p: &Local| {
            let t = Uniform::new(0.);
            let u = t.kernel();
            let distance = |i: &Kernel| {
                let a = i.add(&u);
                let b = a.mul(&a).add(&a);
                let d = Kernel::x().sub(&b.mul(&b));
                d.mul(&d).add(&Kernel::y())
            };
            let left = Kernel::min_over(8, distance);
            let right = Kernel::max_over(5, distance);
            let color = Rgba::new(
                left.mul(&Kernel::constant(0.001)),
                right.mul(&Kernel::constant(1. / 1_048_576.)),
                0.5,
                1.,
            );
            let program = CpuScene::compile_with_search(
                &Lattice::new(SHAPE),
                pixelflow_graphics::render::scene::CpuField {
                    color: &color,
                    params: [t],
                    sampling: None,
                },
                &p.model(),
            )
            .expect("sibling offers");
            Run::ready(program, t)
        };
        let ordinal = build(&p);
        // Raise the price of the remaining pixel arithmetic only at the minimum.
        p.gates.push(Gate {
            scope: "index".into(),
            row: "calls.materialize".into(),
            bias: false,
            keys: vec![Key {
                path: vec![],
                token: 0x200 + 10,
            }],
        });
        let split = build(&p);
        p.gates[0].keys.clear();
        p.gates[0].bias = true;
        let mixed = build(&p);
        let width = SHAPE[0] as usize;
        assert_eq!(ordinal.variants[0].sizes, (2, 8 + 5));
        assert_eq!(split.variants[0].sizes, (2, 8 * width + 5));
        assert_eq!(mixed.variants[0].sizes, (2, (8 + 5) * width));
        assert_ne!(ordinal.variants[0].residual, split.variants[0].residual);
        assert_ne!(mixed.variants[0].residual, split.variants[0].residual);
        assert_eq!(ordinal.diff(&split), 0);
        assert_eq!(ordinal.diff(&mixed), 0);
    }

    #[test]
    fn packed_query_changes_the_real_index_schedule_and_reaches_emission() {
        let base = pixelflow_codegen::dag_attention::learned_frame_prior();
        let stock = base.coefficients();
        let mut alt = stock.clone();
        for (key, v) in &mut alt {
            if !pixelflow_pipeline::dag_attention::budget(key.0) && key.0 != "calls.materialize" {
                *v ^= 1;
            }
        }
        alt.insert(("calls.materialize", "residual"), 1_000_000);
        let mut policy = Policy::new(&stock, &alt).with_frame_prior();
        let q = Suite::REGULAR.query(0);
        let off = Suite::REGULAR.query(1);
        let bit = (0..512)
            .find(|&b| support(q, b) != support(off, b))
            .expect("distinct roots");
        let c = policy.columns.get_mut("calls.materialize").unwrap();
        c.flip(bit);
        c.bias = support(off, bit);
        let (color, _) = scene(0);
        let selected = policy.frame_model(cpu_scene_kernel(&color).term());
        assert_eq!(selected.calls.materialize.residual, 1_000_000);
        assert_eq!(
            policy
                .frame_model(cpu_scene_kernel(&scene(1).0).term())
                .calls
                .materialize
                .residual,
            base.calls.materialize.residual
        );
        let observed = Arc::new(Mutex::new(std::collections::BTreeSet::new()));
        let seen = observed.clone();
        let observed_model = selected.observe(move |o| {
            if o.inputs.iter().any(|&n| n > 0) {
                seen.lock().unwrap().insert(o.site.row());
            }
        });
        let cheap = Run::new(0, base);
        let costly = Run::new(0, &observed_model);
        let hits = observed.lock().unwrap();
        assert!(
            hits.contains("calls.direct") && hits.contains("calls.materialize"),
            "{hits:?}"
        );
        assert!(
            hits.iter().any(|r| r.starts_with("allocation.")),
            "{hits:?}"
        );
        assert_eq!(cheap.variants[0].sizes, (1, 8));
        assert_eq!(costly.variants[0].sizes, (1, 8 * SHAPE[0] as usize));
        assert_ne!(cheap.variants[0].residual, costly.variants[0].residual);
        assert!(Run::new(0, base).same(&cheap));
        assert_eq!(cheap.diff(&costly), 0);
    }
}
