//! Matched rollouts. Arm order is always incumbent, proposal.
mod factorial;
pub use factorial::scan;
mod flat;
mod frames;
pub use frames::local::serve;
pub use frames::{ablate, verify_policy};
mod guided;
#[cfg(feature = "metal-schedule-bench")]
mod metal;
mod probes;
mod sequence;
mod special;
mod tiled;
pub(crate) mod train;
use pixelflow_codegen::{dag_attention::learned_frame_prior, platform_search_model};
use pixelflow_search::egraph::decision::{DecisionSchema, SearchModel, Site};
pub use train::{Setup, learn, preunion, resume, run};

pub struct Pair {
    pub samples: [Vec<f64>; 2],
    pub identical: bool,
    pub changed_outputs: usize,
}

trait Suite {
    fn prior(&self) -> &'static SearchModel;
    fn query(&self, i: usize) -> [u64; 8];
    fn four(
        &mut self,
        i: usize,
        m: [&SearchModel; 4],
        seed: u64,
        rounds: usize,
    ) -> factorial::Table;
    fn len(&self) -> usize;
    fn name(&self, i: usize) -> &str;
    fn pair(&mut self, i: usize, m: [&SearchModel; 2], seed: u64, rounds: usize) -> Pair;
}
macro_rules! suite {
    ($module:ident) => {
        suite!($module, platform_search_model);
    };
    ($module:ident, $prior:ident) => {
        impl Suite for $module::Suite {
            fn prior(&self) -> &'static SearchModel {
                $prior()
            }
            fn query(&self, i: usize) -> [u64; 8] {
                self.query(i)
            }
            fn four(
                &mut self,
                i: usize,
                m: [&SearchModel; 4],
                seed: u64,
                rounds: usize,
            ) -> factorial::Table {
                self.four(i, m, seed, rounds)
            }
            fn len(&self) -> usize {
                self.len()
            }
            fn name(&self, i: usize) -> &str {
                self.name(i)
            }
            fn pair(&mut self, i: usize, m: [&SearchModel; 2], seed: u64, rounds: usize) -> Pair {
                self.pair(i, m, seed, rounds)
            }
        }
    };
}
suite!(flat);
suite!(frames, learned_frame_prior);
suite!(special);
suite!(sequence);
suite!(tiled);
suite!(guided);
#[cfg(feature = "metal-schedule-bench")]
suite!(metal);
// Measure calibration before seeing any arm. On a busy machine a single
// session can start in a transient slower clock regime and reject every
// subsequent comparison. Keep the fastest of five independent openings.
// Both boundaries of every intervention must still agree with it.
fn calibrated() -> pixelflow_pipeline::jit_bench::BenchSession {
    let sessions = [(); 5].map(|_| pixelflow_pipeline::jit_bench::BenchSession::new());
    let rates = sessions.each_ref().map(|s| s.calibration_ns());
    assert!(rates.iter().all(|v| v.is_finite() && *v > 0.));
    eprintln!("opening clock samples {rates:?}");
    sessions
        .into_iter()
        .min_by(|a, b| a.calibration_ns().total_cmp(&b.calibration_ns()))
        .unwrap()
}

struct Suites {
    probes: bool,
    packed: bool,
}

struct Corpus(Vec<Box<dyn Suite>>);
impl Corpus {
    // Collection, replay and factorial scans must agree on case order.
    fn new(schema: DecisionSchema, Suites { probes, packed }: Suites) -> Self {
        let mut suites: Vec<Box<dyn Suite>> = vec![
            Box::new(flat::Suite::new()),
            Box::new(special::Suite::new()),
            Box::new(sequence::Suite),
            Box::new(tiled::Suite::new()),
            Box::new(guided::Suite::new()),
            #[cfg(feature = "metal-schedule-bench")]
            Box::new(metal::Suite::new()),
        ];
        if probes {
            suites.push(Box::new(special::Suite::probes()));
        }
        if packed {
            suites.push(Box::new(frames::Suite::REGULAR));
        }
        if schema.includes(Site::Call("band").row()) {
            suites.push(Box::new(frames::Suite::BAND));
        }
        if schema.includes("costs.extraction.routing") {
            suites.push(Box::new(tiled::Suite::routing()));
        }
        Self(suites)
    }
    fn len(&self) -> usize {
        self.0.iter().map(|s| s.len()).sum()
    }
    fn query(&self, i: usize) -> [u64; 8] {
        let (s, j) = self.locate(i);
        self.0[s].query(j)
    }
    fn prior(&self, i: usize) -> &'static SearchModel {
        self.0[self.locate(i).0].prior()
    }

    fn locate(&self, mut i: usize) -> (usize, usize) {
        for (slot, s) in self.0.iter().enumerate() {
            if i < s.len() {
                return (slot, i);
            }
            i -= s.len();
        }
        panic!("unknown training kernel")
    }
    fn name(&self, i: usize) -> &str {
        let (s, j) = self.locate(i);
        self.0[s].name(j)
    }
    fn pair(&mut self, i: usize, m: [&SearchModel; 2], seed: u64, rounds: usize) -> Pair {
        let (s, j) = self.locate(i);
        self.0[s].pair(j, m, seed, rounds)
    }
}

#[test]
fn checkpoint_selects_the_matching_training_cases() {
    for &schema in DecisionSchema::ALL {
        let corpus = Corpus::new(
            schema,
            Suites {
                probes: true,
                packed: true,
            },
        );
        let bands = (0..corpus.len())
            .filter(|&i| corpus.name(i) == "band/lanterns")
            .count();
        assert_eq!(bands, usize::from(schema.includes("bands.cover")));
        let routed = (0..corpus.len())
            .filter(|&i| corpus.name(i) == "routing/coverage")
            .count();
        assert_eq!(
            routed,
            usize::from(schema.includes("costs.extraction.routing"))
        );
    }
}

#[test]
fn query_all_inputs() {
    let corpus = Corpus::new(
        DecisionSchema::current(),
        Suites {
            probes: true,
            packed: true,
        },
    );
    let mut seen = std::collections::BTreeMap::new();
    for i in 0..corpus.len() {
        let bits = corpus.query(i);
        let name = corpus.name(i);
        assert_eq!(bits, corpus.query(i), "non-deterministic query for {name}");
        assert_ne!(bits, [0; 8], "empty query for {name}");
        if let Some(prior) = seen.insert(bits, name) {
            panic!("training inputs {prior} and {name} have identical queries");
        }
    }
}
