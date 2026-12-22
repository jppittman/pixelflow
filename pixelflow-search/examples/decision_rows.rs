//! Export one long-format TSV table. Each row id groups the columns of
//! one score. Sum input * weight within each group to reproduce the score.
//! These are compiler estimates. Timings for fitting come from a separate run.
//!
//! cargo run -p pixelflow-search --example decision_rows > decisions.tsv

use pixelflow_ir::{Kernel, LatticeShape};
use pixelflow_search::egraph::decision::{Observation, SearchModel};
use pixelflow_search::runtime::optimize_runtime_with_search;
use std::io::{self, Write};
use std::sync::{Arc, Mutex};

struct Report<W> {
    out: W,
    next: u64,
}

impl<W: Write> Report<W> {
    fn write(&mut self, case: &str, obs: Observation<'_>) -> io::Result<()> {
        assert_eq!(obs.columns.len(), obs.inputs.len());
        assert_eq!(obs.columns.len(), obs.weights.len());
        let mut sum = 0u128;
        for ((name, &input), &weight) in obs.columns.iter().zip(obs.inputs).zip(obs.weights) {
            sum = input
                .checked_mul(u128::from(weight))
                .and_then(|value| sum.checked_add(value))
                .expect("reported score exceeds u128");
            writeln!(
                self.out,
                "{case}\t{}\t{:?}\t{name}\t{input}\t{weight}\t{}",
                self.next, obs.site, obs.score
            )?;
        }
        assert_eq!(sum, obs.score, "row {} at {:?}", self.next, obs.site);
        self.next += 1;
        Ok(())
    }
}

fn main() -> io::Result<()> {
    let x = Kernel::x();
    let y = Kernel::y();
    let f = x.sin().mul(&y.cos()).by_ref();
    let k = f.at(&x, &y).add(&f.at(&x, y.add(&Kernel::constant(2.))));
    let shape = LatticeShape::new([320, 180]);
    let mut out = io::BufWriter::new(io::stdout());
    writeln!(out, "case\trow\tsite\tcolumn\tinput\tweight\tscore")?;
    let report = Arc::new(Mutex::new(Report { out, next: 0 }));
    let stock = SearchModel::default();
    let mut tree = stock.clone();
    tree.extraction_mut().run_shared.fixed = 2;
    let mut crossing = stock.clone();
    crossing.calls.hold.shared_factors = 150;
    for (case, prices) in [
        ("stock", stock),
        ("costly_second_pass", tree),
        ("value_shared_projection", crossing),
    ] {
        let sink = Arc::clone(&report);
        let model = prices.observe(move |obs| {
            sink.lock()
                .expect("decision log poisoned")
                .write(case, obs)
                .expect("write decision row");
        });
        // A frozen-graph hit omits discovery. Opening a new alternative
        // changes the graph presented to saturation.
        optimize_runtime_with_search(k.term(), shape, &model).expect("admit example kernel");
    }
    let mut data = report.lock().expect("decision log poisoned");
    assert!(data.next > 0, "expected at least one decision");
    data.out.flush()
}
