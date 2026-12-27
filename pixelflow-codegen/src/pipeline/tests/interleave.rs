use super::super::{Isa, RowEmitter, compile_term_with_schedule, isa};
use pixelflow_ir::{Kernel, LatticeShape, Monoid};
use pixelflow_search::egraph::decision::{SearchModel, Site};
use std::sync::{Arc, Mutex};

fn favor(model: &SearchModel, vectors: u32) -> SearchModel {
    model
        .reweighted([
            (("interleave.single", "fixed"), u32::from(vectors != 1)),
            (("interleave.pair", "fixed"), u32::from(vectors != 2)),
            (("interleave.quad", "fixed"), u32::from(vectors != 4)),
        ])
        .expect("all interleave rows registered")
}

#[test]
fn interleave_reprices_real_machine_code_only_at_supported_widths() {
    let x = Kernel::x();
    let y = Kernel::y();
    let field = x.lt(&y).select(x.add(&y), x.mul(&y));
    // 16 full NEON vectors plus a single partial store, forcing a row sweep.
    let shape = LatticeShape::new([67, 5]);
    for tier in [Isa::Neon, Isa::Avx2, Isa::Avx512] {
        let target = tier.guaranteed();
        let model = target.search_model();
        let compile = |m: &SearchModel| {
            RowEmitter { target, model: m }
                .machine(field.term(), shape.into(), None)
                .unwrap()
                .0
                .code
        };
        let mut images = std::collections::BTreeSet::new();
        for vectors in [1, 2, 4] {
            let seen = Arc::new(Mutex::new(Vec::new()));
            let log = seen.clone();
            let trial = favor(model, vectors);
            let table = trial.coefficients();
            let trial = trial.observe(move |o| {
                if let Site::Interleave(width) = o.site {
                    let replay = o
                        .inputs
                        .iter()
                        .zip(o.columns)
                        .map(|(x, &name)| x * u128::from(table[&(o.site.row(), name)]))
                        .sum::<u128>();
                    assert_eq!(replay, o.score);
                    assert_eq!(o.score, u128::from(width != vectors));
                    log.lock().unwrap().push(width);
                }
            });
            let image = compile(&trial);
            let expected: &[u32] = if tier == Isa::Neon { &[1, 2, 4] } else { &[1] };
            assert_eq!(seen.lock().unwrap().as_slice(), expected);
            if trial.interleave == model.interleave {
                assert_eq!(image, compile(model));
            }
            images.insert(image);
        }
        assert_eq!(images.len(), if tier == Isa::Neon { 3 } else { 1 });
    }
    // Run only code for the process target. The extra pitch must survive.
    for vectors in [1, 2, 4] {
        let trial = favor(isa::target().search_model(), vectors);
        let kernel = compile_term_with_schedule(field.term(), shape, &trial).unwrap();
        let origin = [-2.0_f32, 16.25];
        let ctx = [core::ptr::null(), origin.as_ptr()];
        let mut output = [-999_f32; 71 * 5];
        // SAFETY: this field reads only the origin and writes 67 of 71 samples per row.
        unsafe { kernel.code.call(ctx.as_ptr(), output.as_mut_ptr(), 71) };
        for (j, row) in output.as_chunks::<71>().0.iter().enumerate() {
            for (i, &actual) in row.iter().enumerate() {
                let x = origin[0] + i as f32;
                let y = origin[1] + j as f32;
                let want = if i >= 67 {
                    -999.0
                } else if x < y {
                    x + y
                } else {
                    x * y
                };
                assert_eq!(
                    actual.to_bits(),
                    want.to_bits(),
                    "{vectors} vectors at {i},{j}"
                );
            }
        }
    }
}

#[test]
fn interleave_excludes_reductions_and_incomplete_groups() {
    let target = Isa::Neon.guaranteed();
    let x = Kernel::x();
    let reduced = Kernel::over(Monoid::SUM, 0..12, |i| x.add(i));
    for (field, width, expected) in [
        (&x, 3, vec![]),
        (&x, 13, vec![1]),
        (&x, 25, vec![1, 2]),
        (&reduced, 33, vec![]),
    ] {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = seen.clone();
        let trial = favor(target.search_model(), 4).observe(move |o| {
            if let Site::Interleave(group) = o.site {
                log.lock().unwrap().push(group);
            }
        });
        let shape = LatticeShape::new([width, 3]);
        let (image, _) = RowEmitter {
            target,
            model: &trial,
        }
        .machine(field.term(), shape.into(), None)
        .unwrap();
        assert_eq!(*seen.lock().unwrap(), expected);
        // A tie after excluding the requested group must preserve the single loop.
        let single = favor(target.search_model(), 1);
        let (baseline, _) = RowEmitter {
            target,
            model: &single,
        }
        .machine(field.term(), shape.into(), None)
        .unwrap();
        assert_eq!(image.code, baseline.code);
    }
}
