//! Replay an explicitly verified prefix of a fit into a new directory.
//! Recompute projectors and consume the original RNG draws. Invalid or
//! mismatched records must never be treated as a cache miss.
use super::*;
use serde_json::Value;
use std::{collections::VecDeque, fs, path::PathBuf};

#[derive(Default)]
pub(super) struct Replay {
    root: Option<PathBuf>,
    trials: VecDeque<String>,
    mixed: Vec<VecDeque<String>>,
}

fn read(path: &Path) -> VecDeque<String> {
    let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert!(
        text.ends_with('\n'),
        "missing complete record in {}",
        path.display()
    );
    text.lines().map(str::to_owned).collect()
}

fn uses_dependencies(config: &Value) -> bool {
    assert!(config.is_object(), "invalid setup document");
    match config.get("pair_evidence") {
        None => {
            eprintln!("replaying historical pair order");
            false
        }
        Some(v) => {
            assert_eq!(v, 1, "unknown dependency evidence version");
            true
        }
    }
}

impl Replay {
    // Preserve the RNG draws and input order of older recorded prefixes.
    pub(super) fn dependencies(&self) -> bool {
        let Some(root) = &self.root else { return true };
        let config: Value =
            serde_json::from_str(&fs::read_to_string(root.join("setup.json")).unwrap()).unwrap();
        uses_dependencies(&config)
    }
    pub(super) fn schema(&self) -> Option<DecisionSchema> {
        self.root
            .as_ref()
            .map(|r| schema(&super::super::factorial::checkpoint(&r.join("stock.tsv"))))
    }
    pub(super) fn open(root: &Path, epochs: usize) -> Self {
        let trials = read(&root.join("trace.jsonl"));
        let mixed: Vec<_> = (0..epochs)
            .map(|e| read(&root.join(format!("mixed-{e}.jsonl"))))
            .collect();
        println!(
            "Replaying {} trials and {:?} quartets from {}",
            trials.len(),
            mixed.iter().map(|v| v.len()).collect::<Vec<_>>(),
            root.display()
        );
        Self {
            root: Some(root.to_owned()),
            trials,
            mixed,
        }
    }

    pub(super) fn check(&self, path: &Path) {
        if let Some(root) = &self.root {
            let old = root.join(path.file_name().unwrap());
            assert_eq!(
                fs::read(old).unwrap(),
                fs::read(path).unwrap(),
                "changed {}",
                path.display()
            );
        }
    }

    pub(super) fn trial(
        &mut self,
        name: &str,
        seed: u64,
        info: &Value,
        log: &mut File,
    ) -> Option<Trial> {
        let line = self.trials.pop_front()?;
        let v: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(v["case"], name);
        assert_eq!(v["seed"], seed);
        assert_eq!(&v["info"], info);
        let keys = platform_search_model().coefficients();
        let rows: BTreeSet<_> = keys.keys().map(|k| k.0).collect();
        let visits = [0, 1].map(|i| {
            v["visits"][i]
                .as_object()
                .unwrap()
                .iter()
                .map(|(k, n)| {
                    let row = *rows.get(k.as_str()).expect("unknown replay row");
                    (row, usize::try_from(n.as_u64().unwrap()).unwrap())
                })
                .collect::<Seen>()
        });
        let trial = Trial {
            visits,
            times: serde_json::from_value(v["median_fs"].clone()).unwrap(),
        };
        assert_eq!(v["identical"], trial.times.is_none());
        assert_eq!(v["gradient_fs"], json!(trial.delta()));
        writeln!(log, "{line}").unwrap();
        Some(trial)
    }

    pub(super) fn quartet(&mut self, epoch: usize) -> Option<(String, Value)> {
        self.root.as_ref()?;
        let line = self.mixed[epoch].pop_front()?;
        let record = serde_json::from_str(&line).unwrap();
        Some((line, record))
    }

    pub(super) fn finish(&self) {
        assert!(
            self.trials.is_empty() && self.mixed.iter().all(VecDeque::is_empty),
            "unconsumed timing records"
        );
    }
}

pub fn resume(src: &Path, dest: &Path) {
    let cfg: Value =
        serde_json::from_str(&fs::read_to_string(src.join("setup.json")).unwrap()).unwrap();
    let mode = cfg["mode"].as_str().unwrap();
    assert!(matches!(mode, "second" | "attention" | "collect-matched"));
    let n = |key: &str| usize::try_from(cfg[key].as_u64().unwrap()).unwrap();
    let epochs = n("epochs");
    fit(
        dest,
        Setup {
            mode,
            seed: cfg["seed"].as_u64().unwrap(),
            epochs,
            cases: n("contexts"),
            rounds: n("rounds"),
            directions: (cfg["fixed_directions"] == true)
                .then(|| src.join("proposal-0.tsv"))
                .as_deref(),
        },
        Replay::open(src, epochs),
    );
}

#[cfg(test)]
mod tests {
    use super::uses_dependencies;
    use serde_json::json;

    #[test]
    fn historical_replay_keeps_its_pair_order() {
        assert!(!uses_dependencies(&json!({"mode":"second"})));
        assert!(uses_dependencies(
            &json!({"mode":"second","pair_evidence":1})
        ));
    }

    #[test]
    #[should_panic(expected = "unknown dependency evidence version")]
    fn unknown_pair_order_cannot_replay() {
        uses_dependencies(&json!({"pair_evidence":2}));
    }
}
