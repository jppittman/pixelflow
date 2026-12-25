//! Mixed Boolean derivatives over compiler row selectors. Four corners
//! in order 00, 10, 01, 11. Timings have units and use a signed contrast.
use super::{Corpus, train};
use pixelflow_codegen::dag_attention::parse_prices;
use pixelflow_codegen::platform_search_model;
use pixelflow_pipeline::jit_bench::lattice::{LatticeRun, mixed_cancels};
use pixelflow_search::egraph::decision::{Coefficients, DecisionSchema};
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{File, read_to_string},
    io::Write,
    path::Path,
    sync::{Arc, Mutex},
};

pub(super) struct Table {
    pub(super) ids: [usize; 4],
    pub(super) changed: [usize; 4],
    pub(super) samples: [Vec<f64>; 4],
}

pub(super) fn classes<T>(arms: &[T; 4], eq: impl Fn(&T, &T) -> bool) -> [usize; 4] {
    std::array::from_fn(|i| {
        (0..=i)
            .find(|&j| eq(&arms[i], &arms[j]))
            .expect("nonreflexive execution identity")
    })
}

pub(super) fn mixed([a, b, c, d]: [bool; 4]) -> bool {
    a ^ b ^ c ^ d
}

impl Table {
    pub(super) fn cancelled(ids: [usize; 4], changed: [usize; 4]) -> Self {
        assert!(mixed_cancels(ids), "non-cancelling factorial");
        Self {
            ids,
            changed,
            samples: Default::default(),
        }
    }
    pub(super) fn profile(
        ids: [usize; 4],
        changed: [usize; 4],
        seed: u64,
        n: usize,
        sample: impl FnMut(usize) -> f64,
    ) -> Self {
        if mixed_cancels(ids) {
            return Self::cancelled(ids, changed);
        }
        Self::measure(ids, changed, seed, n, sample)
    }
    // A cancelling mixed effect may have a nonzero first derivative.
    pub(super) fn measure(
        ids: [usize; 4],
        changed: [usize; 4],
        seed: u64,
        n: usize,
        mut sample: impl FnMut(usize) -> f64,
    ) -> Self {
        let mut samples: [Vec<f64>; 4] = Default::default();
        for r in 0..n {
            for pos in 0..4 {
                let i = (seed as usize + r + if r % 2 == 0 { pos } else { 3 * pos }) % 4;
                samples[i].push(sample(i));
            }
        }
        Self {
            ids,
            changed,
            samples,
        }
    }
    pub(super) fn lattice(run: LatticeRun) -> Self {
        assert_eq!(run.timings.len(), 4);
        let ids = std::array::from_fn(|i| run.timings[i].identical_to);
        let changed = std::array::from_fn(|i| run.timings[i].num.changed_outputs);
        let samples =
            std::array::from_fn(|i| run.timings[i].samples.iter().map(|s| s.get()).collect());
        if run.source_nonfinite != 0 || run.timings.iter().any(|t| t.num.nonfinite_mismatches != 0)
        {
            eprintln!(
                "nonfinite values in factorial: {:?}",
                run.timings.iter().map(|t| t.num).collect::<Vec<_>>()
            );
        }
        Self {
            ids,
            changed,
            samples,
        }
    }
    pub(super) fn medians(&self, n: usize) -> Option<[i128; 4]> {
        for i in 0..4 {
            assert!(self.ids[i] <= i && self.ids[self.ids[i]] == self.ids[i]);
            assert_eq!(
                self.changed[i], self.changed[self.ids[i]],
                "replica disagrees"
            );
        }
        if mixed_cancels(self.ids) {
            assert!(self.samples.iter().all(Vec::is_empty));
            return None;
        }
        assert!(self.samples.iter().all(|s| s.len() == n));
        // Give byte-identical executions one common timing estimate.
        Some(self.ids.map(|id| {
            let group: Vec<_> = (0..4)
                .filter(|&i| self.ids[i] == id)
                .flat_map(|i| self.samples[i].iter().copied())
                .collect();
            train::fs_median(&group)
        }))
    }
}

pub(super) fn schema(table: &Coefficients) -> DecisionSchema {
    DecisionSchema::identify(table).expect("incomplete or unknown decision matrix")
}

pub(super) fn checkpoint(table: &Path) -> Coefficients {
    let text = read_to_string(table).expect("read complete price matrix");
    parse_prices(&text)
}

#[test]
fn checkpoints_preserve_old_row_names_and_require_every_column() {
    use pixelflow_pipeline::dag_attention::Policy;
    for &revision in DecisionSchema::ALL {
        let stock = revision.project(platform_search_model().coefficients());
        let bands = revision.includes("bands.cover");
        let mut text = String::from("matrix_row\tcolumn\tweight\n");
        let mut alt = stock.clone();
        for (&(r, c), v) in &mut alt {
            *v ^= 1;
            text.push_str(&format!("{r}\t{c}\t{v}\n"));
        }
        let table = parse_prices(&text);
        assert_eq!(table, alt);
        let p = Policy::new(&stock, &table);
        assert_eq!(p.columns.contains_key("bands.cover"), bands);
        let expected: BTreeSet<_> = stock.keys().map(|k| k.0).collect();
        assert!(p.columns.keys().map(String::as_str).eq(expected));
        let entry = text.lines().nth(1).unwrap();
        let duplicate = format!("{text}{entry}\n");
        let unknown = text.replacen(entry, "bad.row\tbad.column\t1", 1);
        for bad in [duplicate, unknown] {
            assert!(std::panic::catch_unwind(|| parse_prices(&bad)).is_err());
        }
        let partial = text
            .lines()
            .filter(|l| {
                !l.starts_with(if bands {
                    "bands.cover\tbytes\t"
                } else {
                    "allocation.reuse\thome\t"
                })
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(std::panic::catch_unwind(|| parse_prices(&partial)).is_err());
    }
}

/// Compile four policies per plan line against the fixed training corpus.
/// A malformed plan, an incomplete policy or a duplicate output path is an error.
pub fn scan(incumbent: Option<&Path>, table: &Path, plan: &Path, out: &Path) {
    let base = platform_search_model();
    let alt = checkpoint(table);
    let revision = schema(&alt);
    let stock = match incumbent {
        Some(path) => checkpoint(path),
        None => revision.project(base.coefficients()),
    };
    assert!(stock.keys().eq(alt.keys()), "mismatched price schemas");
    let rows: BTreeSet<_> = stock.keys().map(|k| k.0).collect();
    let mut corpus = Corpus::new(
        revision,
        super::Suites {
            probes: incumbent.is_some(),
            packed: false,
        },
    );
    let cases: BTreeMap<_, _> = (0..corpus.len())
        .map(|i| (corpus.name(i).to_owned(), i))
        .collect();
    assert_eq!(cases.len(), corpus.len());
    let mut log = File::create_new(out).expect("use fresh factorial log");
    let jobs = read_to_string(plan).expect("read factorial plan");
    let mut count = 0;
    for line in jobs.lines() {
        let parts: Vec<_> = line.split('\t').collect();
        let [case, x, y, home, seed, n] = parts[..] else {
            panic!("invalid job {line}")
        };
        assert!(x < y && rows.contains(x) && rows.contains(y));
        let home = home.parse::<bool>().unwrap();
        let n = n.parse::<usize>().unwrap();
        let seed = seed.parse::<u64>().unwrap();
        assert!(n >= 4 && n % 4 == 0 && seed < (1 << 60));
        if home {
            assert!(x != "allocation.reuse" && y != "allocation.reuse");
        }
        let traces = [(); 4].map(|_| Arc::new(Mutex::new(BTreeMap::new())));
        let policies = [0, 1, 2, 3].map(|bits| {
            let values = stock.iter().map(|(&k, &v)| {
                let value = if home && k == ("allocation.reuse", "home") {
                    2
                } else if (bits & 1 != 0 && k.0 == x) || (bits & 2 != 0 && k.0 == y) {
                    alt[&k]
                } else {
                    v
                };
                (k, value)
            });
            train::traced(base.reweighted(values).unwrap(), traces[bits].clone())
        });
        for (bit, row) in [(1, x), (2, y)] {
            assert!(
                stock.iter().any(|(k, v)| k.0 == row && *v != alt[k]),
                "no change at {row} arm {bit}"
            );
        }
        let (s, k) = corpus.locate(cases[case]);
        eprintln!("job {count} {line}");
        let run = corpus.0[s].four(k, policies.each_ref(), seed, n);
        let times = run.medians(n);
        let visits = traces.map(|log| log.lock().unwrap().clone());
        let active = |r: &str| visits.each_ref().map(|v| v.contains_key(r));
        let affected: Vec<_> = rows.iter().filter(|r| mixed(active(r))).collect();
        let both = [x, y].map(|r| active(r).contains(&true));
        if times.is_some() {
            assert_eq!(
                both,
                [true, true],
                "unobserved row changed the emitted program"
            );
        }
        // Exact GF(2) mixed derivative of a one-hot terminal identity.
        let parity: Vec<_> = (0..4)
            .filter(|&id| mixed(run.ids.map(|x| x == id)))
            .collect();
        let signed = times.map_or(0, |[a, b, c, d]| a - b - c + d);
        let wins = times.map(|t| t.map(|v| 100 * v < 98 * t[0]));
        let threshold_mixed = wins.is_some_and(mixed);
        writeln!(log,"{}",json!({"case":case,"x":x,"y":y,"home":home,"seed":seed,"rounds":n,
            "hits":[active(x),active(y)],"mixed_reach":affected,"classes":run.ids,"mixed_identity":parity,
            "changed_outputs":run.changed,"samples_ns":run.samples,"times_fs":times,"contrast_fs":signed,
            "beats_2pct":wins,"mixed_win":threshold_mixed})).unwrap();
        count += 1;
    }
    assert!(count > 0, "empty factorial plan");
    log.sync_all().unwrap();
    println!("{count} completed factorials");
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parity_cancellation_is_not_arithmetic_cancellation() {
        let ids = [0, 1, 1, 0];
        assert!(!mixed(ids.map(|v| v == 1)));
        assert!(!mixed_cancels(ids));
        let t = Table::profile(ids, [0; 4], 13, 4, |i| if ids[i] == 0 { 10. } else { 16. });
        let [a, b, c, d] = t.medians(4).unwrap();
        assert_eq!(a - b - c + d, -12_000_000);
        assert!(mixed_cancels([0, 0, 2, 2]) && mixed_cancels([0, 1, 0, 1]));
    }
    #[test]
    fn joint_only_improvement_is_visible() {
        let ids = [0, 0, 0, 3];
        assert!(mixed(ids.map(|v| v == 3)));
        assert!(!mixed_cancels(ids));
        let t = Table::profile(ids, [0; 4], 0, 8, |i| if i == 3 { 6. } else { 10. });
        let [a, b, c, d] = t.medians(8).unwrap();
        assert_eq!(a - b - c + d, -4_000_000);
    }
}
