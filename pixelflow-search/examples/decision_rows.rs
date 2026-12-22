//! Export one long-format TSV table. Each row id groups the columns of
//! one score. Sum input * weight within each group to reproduce the score.
//! These are compiler estimates. Timings for fitting come from a separate run.
//!
//! cargo run -p pixelflow-search --example decision_rows -- --coefficients > coefficients.tsv
//! cargo run -p pixelflow-search --example decision_rows > decisions.tsv
//! cargo run -p pixelflow-search --example decision_rows -- --sweep > sweep.tsv

use pixelflow_ir::{Kernel, LatticeShape};
use pixelflow_search::egraph::decision::{Coefficients, Observation, SearchModel, Site};
use pixelflow_search::runtime::{optimize_runtime_with_search, saturation_cache_stats};
use std::io::{self, Write};
use std::sync::{Arc, Mutex};

struct Report<W> {
    out: W,
    next: u64,
}

impl<W: Write> Report<W> {
    fn write(&mut self, case: &str, table: &Coefficients, obs: Observation<'_>) -> io::Result<()> {
        assert_eq!(obs.columns.len(), obs.inputs.len());
        assert_eq!(obs.columns.len(), obs.weights.len());
        let row = obs.site.row();
        let mut sum = 0u128;
        for ((&name, &input), &weight) in obs.columns.iter().zip(obs.inputs).zip(obs.weights) {
            assert_eq!(table[&(row, name)], weight, "mismatched {row}.{name}");
            sum = input
                .checked_mul(u128::from(weight))
                .and_then(|value| sum.checked_add(value))
                .expect("reported score exceeds u128");
            writeln!(
                self.out,
                "{case}\t{}\t{:?}\t{row}\t{name}\t{input}\t{weight}\t{}",
                self.next, obs.site, obs.score
            )?;
        }
        assert_eq!(sum, obs.score, "row {} at {:?}", self.next, obs.site);
        self.next += 1;
        Ok(())
    }
}

#[derive(Default)]
struct Counts {
    open: Option<u128>,
    hold: Option<u128>,
    expansions: usize,
    rule_prices: usize,
}

impl Counts {
    fn record(&mut self, obs: Observation<'_>) {
        match obs.site {
            Site::Call("open") => {
                assert!(self.open.replace(obs.score).is_none(), "second call quote")
            }
            Site::Call("hold") => {
                assert!(self.hold.replace(obs.score).is_none(), "second hold quote")
            }
            Site::Expansion(_) => self.expansions += 1,
            Site::Rule(_) => self.rule_prices += 1,
            _ => {} // Other sites are included in the full decision log.
        }
    }
}

// Run in a fresh process. Only the observed request contributes to the
// cache counters below. The second request checks observer neutrality.
fn sweep(
    field: &Kernel,
    shape: LatticeShape,
    stock: &SearchModel,
    mut out: impl Write,
) -> Result<(), Box<dyn std::error::Error>> {
    writeln!(
        out,
        "direction\tweight\topen\thold\texpansions\trule_prices\tmisses\thits\tlinked_expression"
    )?;
    let mut ids = Vec::new();
    let up = (0..=200).map(|v| ("up", v));
    let down = (0..=200).rev().map(|v| ("down", v));
    for (direction, weight) in up.chain(down) {
        let prices = stock.reweighted([(("calls.hold", "shared_factors"), weight)])?;
        let counts = Arc::new(Mutex::new(Counts::default()));
        let sink = Arc::clone(&counts);
        let observed = prices.clone().observe(move |obs| {
            sink.lock().expect("sweep counters poisoned").record(obs);
        });
        let run = |m| {
            optimize_runtime_with_search(field.term(), shape, m)
                .expect("admit example kernel during sweep")
        };
        let before = saturation_cache_stats();
        let first = run(&observed);
        let after = saturation_cache_stats();
        let plain = run(&prices);
        let key = plain.0.term(plain.1).key();
        assert_eq!(
            first.0.term(first.1).key(),
            key,
            "tracing changed the expression"
        );
        let id = ids.iter().position(|v| *v == key).unwrap_or_else(|| {
            ids.push(key);
            ids.len() - 1
        });
        let seen = counts.lock().expect("sweep counters poisoned");
        let open = seen.open.expect("missing open quote");
        let hold = seen.hold.expect("missing hold quote");
        writeln!(
            out,
            "{direction}\t{weight}\t{open}\t{hold}\t{}\t{}\t{}\t{}\t{id}",
            seen.expansions,
            seen.rule_prices,
            after.misses - before.misses,
            after.hits - before.hits,
        )?;
    }
    out.flush()?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let x = Kernel::x();
    let y = Kernel::y();
    let f = x.sin().mul(&y.cos()).by_ref();
    let k = f.at(&x, &y).add(&f.at(&x, y.add(&Kernel::constant(2.))));
    let shape = LatticeShape::new([320, 180]);
    let stock = SearchModel::default();
    let mut out = io::BufWriter::new(io::stdout());
    match std::env::args_os().skip(1).collect::<Vec<_>>().as_slice() {
        [] => {}
        [arg] if arg == "--coefficients" => {
            writeln!(out, "matrix_row\tcolumn\tweight")?;
            for ((row, column), weight) in stock.coefficients() {
                writeln!(out, "{row}\t{column}\t{weight}")?;
            }
            out.flush()?;
            return Ok(());
        }
        [arg] if arg == "--sweep" => return sweep(&k, shape, &stock, out),
        _ => return Err("usage: decision_rows [--coefficients | --sweep]".into()),
    }
    writeln!(
        out,
        "case\trow\tsite\tmatrix_row\tcolumn\tinput\tweight\tscore"
    )?;
    let report = Arc::new(Mutex::new(Report { out, next: 0 }));
    let tree = stock.reweighted([(("costs.extraction.run_shared", "fixed"), 2)])?;
    let crossing = stock.reweighted([(("calls.hold", "shared_factors"), 150)])?;
    for (case, prices) in [
        ("stock", stock),
        ("costly_second_pass", tree),
        ("value_shared_projection", crossing),
    ] {
        let sink = Arc::clone(&report);
        let table = prices.coefficients();
        let model = prices.observe(move |obs| {
            sink.lock()
                .expect("decision log poisoned")
                .write(case, &table, obs)
                .expect("write decision row");
        });
        // A frozen-graph hit omits discovery. Opening a new alternative
        // changes the graph presented to saturation.
        optimize_runtime_with_search(k.term(), shape, &model).expect("admit example kernel");
    }
    let mut data = report.lock().expect("decision log poisoned");
    assert!(data.next > 0, "expected at least one decision");
    data.out.flush()?;
    Ok(())
}
