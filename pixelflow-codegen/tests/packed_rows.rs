use pixelflow_codegen::packed::{Program, ShapeMismatch};
use pixelflow_ir::{
    arena::{BufferDecl, BufferIdentity},
    contraction::PackedRows,
};
use pixelflow_search::contraction::rows::candidates;

fn decl([height, width]: [u32; 2]) -> BufferDecl {
    BufferDecl {
        id: BufferIdentity::mint(),
        width,
        height,
    }
}

#[test]
fn invalid_inputs_leave_output_intact() {
    assert!(PackedRows::new(decl([2, 2]), decl([32, 3])).is_none());
    assert!(PackedRows::new(decl([0, 1]), decl([32, 1])).is_none());
    let d = decl([32, 1]);
    let mut p = Program::compile(PackedRows::new(d, d).unwrap());
    let mut out = [42; 32];
    assert_eq!(
        p.execute([&[1; 32], &[0; 32]], &mut out),
        Err(ShapeMismatch)
    );
    assert_eq!(p.execute([&[], &[]], &mut out), Err(ShapeMismatch));
    assert_eq!(out, [42; 32]);
}

#[test]
fn all_schedules_overwrite_and_match_rectangular_reference() {
    for [m, k, w] in [[3, 96, 65], [256, 512, 12], [1024, 1024, 32]] {
        let shape = PackedRows::new(decl([m, k / 32]), decl([k, w])).unwrap();
        let data = |len: u32| {
            (0..len)
                .map(|i| i.wrapping_mul(0x8967abcd).rotate_left(i % 32))
                .collect::<Vec<_>>()
        };
        let a = data(m * k / 32);
        let b = data(k * w);
        let mut expected = vec![0; (m * w) as usize];
        for i in 0..m {
            for j in 0..k {
                if a[((i * k + j) / 32) as usize] >> (j % 32) & 1 != 0 {
                    for t in 0..w {
                        expected[(i * w + t) as usize] ^= b[(j * w + t) as usize];
                    }
                }
            }
        }
        let mut out = vec![1; expected.len()];
        for p in candidates(shape) {
            let mut code = Program::from_plan(p);
            code.execute([&a, &b], &mut out).unwrap();
            assert_eq!(out, expected, "{p:?}");
            code.execute([&vec![0; a.len()], &b], &mut out).unwrap();
            assert!(out.iter().all(|x| *x == 0));
        }
    }
}

#[test]
fn portable_kernel_matches_row_storage() {
    let left = decl([3, 2]);
    let right = decl([64, 3]);
    let shape = PackedRows::new(left, right).unwrap();
    let a = [1u32, 0, 0, 1 << 31, 0x80000001, 1];
    let b: Vec<u32> = (0u32..192)
        .map(|x| x.wrapping_mul(0x9876543) ^ 0x7fc12345)
        .collect();
    let mut expected = [0; 9];
    Program::compile(shape)
        .execute([&a, &b], &mut expected)
        .unwrap();
    let linked = pixelflow_codegen::jit_cache::compile(&shape.kernel(), shape.shape()).unwrap();
    let mut ctx: Vec<*const f32> = linked
        .buffers
        .iter()
        .map(|buf| {
            if buf.id == left.id {
                a.as_ptr().cast()
            } else {
                assert_eq!(buf.id, right.id);
                b.as_ptr().cast()
            }
        })
        .collect();
    let origin = [0f32; 2];
    ctx.extend([origin.as_ptr(), origin.as_ptr()]);
    let mut out = [0u32; 9];
    // SAFETY: Both tables have their declared sizes, the two origins are
    // live and the output holds three complete rows with pitch three.
    unsafe {
        linked.kernel.call(ctx.as_ptr(), out.as_mut_ptr().cast(), 3);
    }
    assert_eq!(out, expected);
}

#[test]
fn budget_can_select_a_point_no_linear_price_can_reach() {
    use pixelflow_search::contraction::rows::Frontier;
    use std::time::Duration;
    let shape = PackedRows::new(decl([512, 16]), decl([512, 16])).unwrap();
    let us = Duration::from_micros;
    let frontier = Frontier::measure(shape, usize::MAX, |p| us([100, 99, 60][p.depth()]));
    assert_eq!(frontier.points().len(), 3);
    assert_eq!(frontier.pick(0, us(0)).latency, us(100));
    assert_eq!(frontier.pick(24576, us(0)).latency, us(99));
    assert_eq!(frontier.pick(usize::MAX, us(0)).latency, us(60));
    assert_eq!(frontier.pick(usize::MAX, us(2000)).latency, us(100));
    let tied = Frontier::measure(shape, 24576, |p| {
        assert!(p.depth() < 2);
        us(1)
    });
    assert_eq!(tied.points().len(), 1);
    assert_eq!(tied.pick(usize::MAX, Duration::MAX).scratch_bytes, 0);
}

#[test]
fn both_frozen_rank_products_match_the_boolean_dot_products() {
    use pixelflow_search::{contraction::rows, egraph::RankTable};
    for i in 0..2 {
        let _table = RankTable::schedule(
            |choices| rows::select(choices[i].0),
            |plan, [left, right], out| {
                let [m, k, n] = plan.product().dimensions();
                assert_eq!(k, 32);
                assert_eq!(m, left.len());
                let w = n / 32;
                out.fill(u32::MAX);
                Program::from_plan(plan)
                    .execute([left, right], out)
                    .unwrap();
                for c in 0..n {
                    let column = (0..k).fold(0, |acc, j| {
                        acc | (((right[j * w + c / 32] >> (c % 32)) & 1) << j)
                    });
                    for (r, &word) in left.iter().enumerate() {
                        let bit = (out[r * w + c / 32] >> (c % 32)) & 1;
                        assert_eq!(bit, (word & column).count_ones() & 1, "{r} {c}");
                    }
                }
            },
        );
    }
}

#[test]
fn host_ranks_choose_between_rules_in_one_application() {
    use pixelflow_codegen::packed::rewrite_ranks;
    use pixelflow_ir::OpKind::{Add, Mul};
    use pixelflow_search::egraph::{
        decision::SearchModel,
        native::{ENode, Optimizer, RuleSet, Saturation, optimizer::Budget},
    };
    use std::sync::Arc;
    let host = rewrite_ranks();
    assert!(Arc::ptr_eq(&host, &rewrite_ranks()));
    for (table, expected) in [(Arc::new(host.neutral()), Add), (host, Mul)] {
        let policy = SearchModel::default().with_rewrite_ranks(table);
        let mut opt = Optimizer::production()
            .model(&policy)
            .budget(Budget::Applications(1));
        assert!(opt.saturation_key().is_none());
        let mut graph = Saturation::over(RuleSet::production());
        let x = graph.add(ENode::Var(0));
        let y = graph.add(ENode::Var(1));
        let pairs = [Add, Mul].map(|op| (op, graph.add(ENode::apply(op, &[x, y]))));
        assert_eq!(graph.find_rewrite_matches().len(), 2);
        let _stats = opt.saturate_term(&mut graph);
        assert_eq!(graph.application_count(), 1);
        for (op, c) in pairs {
            let applied = graph
                .nodes(graph.find(c))
                .any(|n| *n == ENode::apply(op, &[y, x]));
            assert_eq!(
                applied,
                op == expected,
                "wrong committed operand swap at {op:?}"
            );
        }
        eprintln!("one application over Add and Mul committed {expected:?}");
    }
}
