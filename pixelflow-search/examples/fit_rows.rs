//! Fit only rows labelled train. Write scored CSV to stdout and coefficients
//! to stderr. Input is the packed_picker --lhs output.
use pixelflow_ir::{
    arena::{BufferDecl, BufferIdentity},
    contraction::PackedRows,
};
use pixelflow_search::contraction::rows::{LatencyModel, Plan, candidates};
struct Row {
    csv: String,
    plan: Plan,
    density: f64,
    ns: f64,
}
fn parse(csv: String) -> Row {
    let v = csv.split(',').collect::<Vec<_>>();
    let int = |i: usize| v[i].parse::<usize>().unwrap();
    let decl = |[height, width]: [usize; 2]| BufferDecl {
        id: BufferIdentity::mint(),
        width: (width / 32) as u32,
        height: height as u32,
    };
    let product = PackedRows::new(decl([int(1), int(2)]), decl([int(2), int(3)])).unwrap();
    let plan = candidates(product)
        .find(|p| p.depth() == int(4) && p.panel() == int(5))
        .unwrap();
    assert_eq!(plan.work().scratch_words * 4, int(6));
    Row {
        plan,
        ns: int(7) as f64,
        density: v[17].parse().unwrap(),
        csv,
    }
}

fn fit(rows: &[Row]) -> LatencyModel {
    // Ridge regression on log time. Positive diagonal makes the normal
    // equations nonsingular even for absent feature combinations.
    let mut a = [[0.; 33]; 32];
    for (i, row) in a.iter_mut().enumerate() {
        row[i] = 1.;
    }
    for r in rows.iter().filter(|r| r.csv.starts_with("train,")) {
        let (base, x) = r.plan.predictors(r.density);
        let y = (r.ns / base).ln();
        for (i, row) in a.iter_mut().enumerate() {
            for (j, v) in x.iter().enumerate() {
                row[j] += x[i] * v;
            }
            row[32] += x[i] * y;
        }
    }
    for i in 0..32 {
        let pivot = a[i][i];
        for v in &mut a[i] {
            *v /= pivot;
        }
        let normalized = a[i];
        for (j, row) in a.iter_mut().enumerate() {
            if j == i {
                continue;
            }
            let f = row[i];
            for (v, c) in row.iter_mut().zip(normalized) {
                *v -= f * c;
            }
        }
    }
    LatencyModel(a.map(|row| row[32]))
}
fn main() {
    let mut lines = std::io::stdin().lines().map(Result::unwrap);
    println!("{},predicted", lines.next().unwrap());
    let rows: Vec<_> = lines.map(parse).collect();
    assert!(rows.iter().any(|r| r.csv.starts_with("train,")));
    let model = fit(&rows);
    eprintln!("{:?}", model.0);
    for r in rows {
        println!("{},{}", r.csv, model.latency(r.plan, r.density).as_nanos());
    }
}
