//! Force opposite prices for two flushes of independent work on one edge.
use super::*;

#[cfg(test)]
#[test]
fn sharing_the_test_preserves_all_true_mixed_and_all_false_samples() {
    use crate::codegen::pipeline::compile_term_with_schedule;
    use crate::ir::OpKind;
    use crate::search::egraph::decision::Site;
    use std::sync::{Arc, Mutex};

    let mut a = ExprArena::new();
    let x = a.push_var(0);
    let y = a.push_var(1);
    let mask = a.push_binary(OpKind::Lt, x, y);
    let plus = a.push_binary(OpKind::Add, x, y);
    let left = a.push_ternary(OpKind::If, mask, plus, y);
    let times = a.push_binary(OpKind::Mul, x, y);
    let right = a.push_ternary(OpKind::If, mask, times, x);
    let root = a.push_binary(OpKind::Add, left, right);
    let shape = LatticeShape::new([67, 5]);
    let mut programs = Vec::new();
    for price in [0, 1] {
        let events = Arc::new(Mutex::new(Vec::new()));
        let log = events.clone();
        let model = isa::target()
            .search_model()
            .reweighted([(("guards.separate", "tests"), price)])
            .unwrap()
            .observe(move |row| {
                if matches!(row.site, Site::JoinGuards | Site::SeparateGuards) {
                    assert_eq!(
                        row.site.row(),
                        if row.site == Site::JoinGuards {
                            "guards.together"
                        } else {
                            "guards.separate"
                        }
                    );
                    log.lock().unwrap().push((row.site, row.score));
                }
            });
        let result = compile_term_with_schedule(a.term(root), shape, &model).unwrap();
        let events = events.lock().unwrap();
        assert!(events.contains(&(Site::JoinGuards, 0)));
        assert!(events.contains(&(Site::SeparateGuards, u128::from(price))));
        let samples = collapse_into(&result.code, &[], &[], [0.0, 0.0], shape);
        for (i, sample) in samples.into_iter().enumerate() {
            let x = (i % 67) as f32;
            let y = (i / 67) as f32;
            let expected = if x < y { (x + y) + (x * y) } else { y + x };
            assert!(
                crate::samples::close(sample, expected),
                "({x}, {y}): {sample} vs {expected}"
            );
        }
        programs.push(result.code.as_bytes().to_vec());
    }
    assert_ne!(programs[0], programs[1]);
}
