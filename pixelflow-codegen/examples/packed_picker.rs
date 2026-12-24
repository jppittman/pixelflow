//! Run with cargo run --release -p pixelflow-codegen --example packed_picker.
//! Timing is per execution with reused allocations, changing input values
//! between shapes. The split is fixed before timing. Times are nanoseconds.
use pixelflow_codegen::packed::Program;
use pixelflow_ir::{
    arena::{BufferDecl, BufferIdentity},
    contraction::PackedRows,
};
use pixelflow_search::contraction::rows::{candidates, select};
use std::{hint::black_box, time::Instant};

const TRAIN: &[[usize; 3]] = &[
    [128, 128, 128],
    [256, 256, 256],
    [512, 512, 512],
    [1024, 1024, 1024],
    [2048, 2048, 2048],
    [256, 1024, 256],
    [256, 2048, 512],
    [512, 1024, 1024],
    [512, 2048, 2048],
    [128, 4096, 4096],
    [1024, 512, 512],
    [1024, 256, 2048],
    [1024, 1024, 2048],
    [1024, 2048, 1024],
    [2048, 1024, 2048],
    [512, 768, 512],
    [192, 384, 160],
    [384, 512, 1024],
    [640, 1024, 512],
    [128, 1536, 256],
    [256, 4096, 1024],
    [256, 2048, 4096],
    [256, 4096, 2048],
    [1024, 4096, 4096],
];
const HOLDOUT: &[[usize; 3]] = &[
    [192, 192, 192],
    [384, 384, 384],
    [768, 768, 768],
    [1536, 1536, 1536],
    [4096, 4096, 4096],
    [512, 1024, 256],
    [384, 2048, 1024],
    [512, 1024, 2048],
    [512, 4096, 4096],
    [256, 3072, 512],
    [640, 2048, 2048],
    [1024, 4096, 1024],
    [2048, 1024, 512],
    [128, 512, 2048],
    [256, 1536, 4096],
    [128, 1024, 160],
];

fn measure(split: &str, [m, k, n]: [usize; 3]) {
    let decl = |r: usize, c: usize| BufferDecl {
        id: BufferIdentity::mint(),
        width: (c / 32) as u32,
        height: r as u32,
    };
    let shape = PackedRows::new(decl(m, k), decl(k, n)).unwrap();
    let mut seed = 0x3451ab8du32;
    let mut data = |len: usize| {
        (0..len)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed
            })
            .collect::<Vec<_>>()
    };
    let a = data(m * k / 32);
    let b = data(k * n / 32);
    let mut oracle = vec![0; m * n / 32];
    for (i, dst) in oracle.chunks_exact_mut(n / 32).enumerate() {
        for j in 0..k {
            if a[(i * k + j) / 32] >> (j % 32) & 1 != 0 {
                for (d, x) in dst.iter_mut().zip(&b[j * (n / 32)..]) {
                    *d ^= x;
                }
            }
        }
    }
    let mut out = vec![0; m * n / 32];
    let mut runs: Vec<_> = candidates(shape)
        .map(|p| {
            let mut code = Program::from_plan(p);
            code.execute([&a, &b], &mut out).unwrap();
            assert_eq!(out, oracle, "{p:?}");
            (code, Vec::new())
        })
        .collect();
    let reps = (200_000_000 / (m * k * n)).max(1);
    let rounds = if n * m * k > 4_000_000_000 { 7 } else { 11 };
    for r in 0..rounds {
        for j in 0..runs.len() {
            let pos = (r + j) % runs.len();
            let (code, times) = &mut runs[pos];
            let t = Instant::now();
            for _ in 0..reps {
                code.execute([&a, &b], black_box(&mut out)).unwrap();
            }
            times.push(t.elapsed().as_nanos() / reps as u128);
        }
    }
    for (code, mut times) in runs {
        times.sort_unstable();
        let p = code.plan();
        let w = p.work();
        print!(
            "{split},{m},{k},{n},{},{},{},{},{},{}",
            p.depth(),
            p.panel(),
            w.scratch_words * 4,
            times[rounds / 2],
            usize::from(p == select(shape)),
            p.score()
        );
        for f in w.features {
            print!(",{f}");
        }
        println!();
    }
}
fn main() {
    println!(
        "split,m,k,n,depth,panel,scratch_bytes,ns,picked,score,scan,traffic,updates,sums,l1,l2,panels"
    );
    for &s in TRAIN {
        measure("train", s);
    }
    for &s in HOLDOUT {
        measure("held", s);
    }
}
