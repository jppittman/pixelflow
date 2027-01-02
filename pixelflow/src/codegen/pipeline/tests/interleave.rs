use super::super::RowEmitter;
use crate::codegen::isa::Isa;
use crate::ir::{Kernel, LatticeShape, Monoid};
use crate::search::egraph::decision::{SearchModel, Site};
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
        .machine(field.term(), shape, None)
        .unwrap();
        assert_eq!(*seen.lock().unwrap(), expected);
        // A tie after excluding the requested group must preserve the single loop.
        let single = favor(target.search_model(), 1);
        let (baseline, _) = RowEmitter {
            target,
            model: &single,
        }
        .machine(field.term(), shape, None)
        .unwrap();
        assert_eq!(image.code, baseline.code);
    }
}
