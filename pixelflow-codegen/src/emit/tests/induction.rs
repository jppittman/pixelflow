//! Compare both prices through the native selector and execute each result.
use super::*;

/// Force each legal representation through the production entry. A
/// cheaper row must change the machine program, never the bits it writes.
#[cfg(test)]
#[test]
fn exact_fold_indices_preserve_loads_samples_and_accumulation_order() {
    use crate::pipeline::compile_term_with_schedule;
    use pixelflow_ir::OpKind;
    use pixelflow_ir::arena::{BufferDecl, BufferIdentity};
    use pixelflow_ir::fold::{Binder, Bound, Fold, Monoid};
    use pixelflow_search::egraph::decision::{Site, induction};
    use std::sync::{Arc, Mutex};

    let table = [0.5_f32, 101.0, 1e8, 1.0, -1e8, 0.5, 3.0, -4.75, 16.5];
    let mut a = ExprArena::new();
    let buf = a.declare_buffer(BufferDecl {
        id: BufferIdentity::mint(),
        width: table.len() as u32,
        height: 1,
    });
    let base = a.push_buffer(buf);
    let slot = Binder::from_slot(0).unwrap();
    let i = a.push_var(slot.var());
    let next = a.push_const(1.0);
    let j = a.push_binary(OpKind::Add, i, next);
    // Raw indices are in [2,8]. Only the unchanged index can bypass
    // truncation. Both the transformed load and i as a real matter.
    let first = a.push_binary(OpKind::RawGather, base, i);
    let second = a.push_binary(OpKind::RawGather, base, j);
    let body = a.push_binary(OpKind::Sub, first, second);
    let body = a.push_binary(OpKind::Add, body, i);
    let x = a.push_var(0);
    let body = a.push_binary(OpKind::Add, body, x);
    let root = a.push_reduce(
        Fold::new(Monoid::SUM, slot),
        Bound::Lit(2),
        Bound::Lit(8),
        body,
    );
    let mut codes = Vec::new();
    for index in [false, true] {
        let events = Arc::new(Mutex::new(Vec::new()));
        let log = events.clone();
        let mut model = isa::target().search_model().clone().observe(move |o| {
            if matches!(o.site, Site::SampleCounter | Site::IndexCounter) {
                log.lock()
                    .unwrap()
                    .push((o.site, o.score, o.inputs.to_vec()));
            }
        });
        let charge = |enabled| induction::Weights {
            setup: u32::from(enabled),
            ..induction::Weights::ZERO
        };
        model.induction = induction::Matrix {
            sample: charge(index),
            index: charge(!index),
        };
        let result = compile_term_with_schedule(a.term(root), batch(), &model).unwrap();
        let observations = events.lock().unwrap();
        assert_eq!(
            &*observations,
            &[
                (Site::SampleCounter, u128::from(index), vec![1, 6, 6, 6]),
                (Site::IndexCounter, u128::from(!index), vec![1, 6, 6, 6]),
            ]
        );
        for (lane, actual) in eval_batch(&result.code, &[table.as_ptr()], &[], 0.25, 0.0)
            .iter()
            .enumerate()
        {
            let x = lane as f32 + 0.25;
            let expected = (2..8).fold(0_f32, |acc, i| {
                acc + (table[i] - table[i + 1] + i as f32 + x)
            });
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "lane {lane}, index {index}"
            );
        }
        codes.push(result.code.as_bytes().to_vec());
    }
    assert_ne!(codes[0], codes[1]);
}

#[cfg(test)]
#[test]
fn induction_policy_respects_bounds_stride_and_nested_scopes() {
    use crate::pipeline::compile_term_with_schedule;
    use pixelflow_ir::fold::{Binder, Bound, Fold, Monoid};
    use pixelflow_ir::{Kernel, OpKind};
    use pixelflow_search::egraph::decision::{Site, induction};
    use std::sync::{Arc, Mutex};
    let log = Arc::new(Mutex::new(Vec::new()));
    let copy = log.clone();
    let mut model = isa::target().search_model().clone().observe(move |o| {
        if o.site == Site::IndexCounter {
            copy.lock().unwrap().push(o.inputs[1]);
        }
    });
    model.induction = induction::Matrix {
        sample: induction::Weights {
            setup: 1,
            ..induction::Weights::ZERO
        },
        index: induction::Weights::ZERO,
    };
    // Even a price of zero may not change an empty, nonunit or
    // uniform-bounded fold. The upper endpoint 2^24 itself is legal.
    let upper = Fold::EXACT_BOUND;
    for (lo, hi, stride, dynamic) in [
        (2, 2, 1, false),
        (3, 19, 2, false),
        (2, 9, 1, true),
        (upper - 3, upper, 1, false),
        (5, 6, 1, false),
    ] {
        let mut a = ExprArena::new();
        let binder = Binder::from_slot(0).unwrap();
        let i = a.push_var(binder.var());
        let x = a.push_var(0);
        let body = a.push_binary(OpKind::Sub, i, x);
        let end = if dynamic {
            let u = a.declare_uniform(pixelflow_ir::Uniform::new(hi as f32).decl());
            Bound::Value(a.push_uniform(u))
        } else {
            Bound::Lit(hi)
        };
        let root = a.push_reduce(
            Fold::strided(Monoid::SUM, binder, stride),
            Bound::Lit(lo),
            end,
            body,
        );
        log.lock().unwrap().clear();
        let r = compile_term_with_schedule(a.term(root), batch(), &model).unwrap();
        let got = eval_batch(&r.code, &[], &[hi as f32], 0.0, 0.0);
        for (lane, v) in got.into_iter().enumerate() {
            let expected = (lo..hi)
                .step_by(stride as usize)
                .fold(0.0_f32, |acc, k| acc + (k as f32 - lane as f32));
            assert_eq!(v.to_bits(), expected.to_bits(), "{lo}..{hi} step {stride}");
        }
        let trips = log.lock().unwrap();
        if dynamic || stride != 1 || lo == hi {
            assert!(trips.is_empty());
        } else if hi - lo > 1 {
            assert_eq!(&*trips, &[u128::from(hi - lo)]);
        }
    }
    log.lock().unwrap().clear();
    let k = Kernel::over(Monoid::SUM, 2..9, |i| {
        Kernel::over(Monoid::SUM, 5..16, |j| i.mul(j).add(&Kernel::x()))
    });
    let r = compile_term_with_schedule(k.term(), batch(), &model).unwrap();
    assert_eq!(&*log.lock().unwrap(), &[7, 11]);
    for (lane, v) in eval_batch(&r.code, &[], &[], 0.0, 0.0)
        .into_iter()
        .enumerate()
    {
        let expected = (2..9)
            .map(|i| (5..16).map(|j| (i * j + lane) as f32).sum::<f32>())
            .sum::<f32>();
        assert_eq!(v.to_bits(), expected.to_bits());
    }
}
