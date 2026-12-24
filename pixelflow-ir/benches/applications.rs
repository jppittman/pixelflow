//! Linking many calls to the same kernel at distinct coordinates.
//! Run with `cargo bench -p pixelflow-ir --bench applications`.

use criterion::{BatchSize, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use pixelflow_ir::{
    ExprArena, ExprId, Kernel, KernelStore, OpKind,
    passes::{expand_refs_many, open_calls},
};
use std::hint::black_box;

fn applications(n: usize) -> (ExprArena, Vec<ExprId>, ExprId) {
    assert!(n > 0);
    let leaf = Kernel::x().sin().add(&Kernel::y().cos()).by_ref();
    let body = Kernel::x().mul(&Kernel::y()).add(&leaf);
    let name = KernelStore::intern(&body);
    let mut arena = ExprArena::new();
    let x = arena.push_var(0);
    let y = arena.push_var(1);
    let mut calls = Vec::with_capacity(n);
    for i in 0..n {
        let c = arena.push_const(i as f32);
        let u = arena.push_binary(OpKind::Add, x, c);
        let v = arena.push_binary(OpKind::Sub, y, c);
        calls.push(arena.push_apply(name.clone(), u, v));
    }
    let sum = calls[1..]
        .iter()
        .fold(calls[0], |s, &v| arena.push_binary(OpKind::Add, s, v));
    (arena, calls, sum)
}

fn link(c: &mut Criterion) {
    let mut group = c.benchmark_group("applications");
    for n in [1, 64, 512, 2_048, 8_192] {
        let (arena, calls, sum) = applications(n);
        group.throughput(Throughput::Elements(n as u64));
        group.bench_function(BenchmarkId::new("open", n), |b| {
            b.iter_batched_ref(
                || arena.clone(),
                |a| {
                    let mut visits = 0;
                    let result = open_calls(a, sum, |_, _, _| visits += 1);
                    assert_eq!(visits, n);
                    black_box(result)
                },
                BatchSize::LargeInput,
            );
        });
        group.bench_function(BenchmarkId::new("expand", n), |b| {
            b.iter_batched_ref(
                || (arena.clone(), calls.clone()),
                |(a, roots)| {
                    expand_refs_many(a, roots);
                    black_box(&*roots);
                },
                BatchSize::LargeInput,
            );
        });
    }
    group.finish();
}

criterion_group!(benches, link);
criterion_main!(benches);
