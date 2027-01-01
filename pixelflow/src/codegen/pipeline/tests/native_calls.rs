//! Native row calls, including their search and binding contracts.
use super::super::compile_term;
use crate::codegen::{aot, emit, isa::Isa, jit_cache};
use crate::ir::{ExprArena, Kernel, LatticeShape, Uniform};
use crate::search::runtime::RowSearch;

fn instruction_words(text: &[u8]) -> impl Iterator<Item = u32> + '_ {
    let (words, remaining) = text.as_chunks::<4>();
    assert!(remaining.is_empty(), "truncated AArch64 instruction");
    words.iter().copied().map(u32::from_le_bytes)
}

#[cfg(feature = "schedule-model")]
#[test]
fn scheduled_rows_use_the_measurement_model_from_search_through_allocation() {
    use std::collections::BTreeSet;
    use std::sync::{Arc, Mutex};

    let gain = Uniform::new(3.);
    let body = Kernel::x().mul(&gain.kernel()).add(&Kernel::y());
    let kernel = body.by_ref().at(Kernel::y(), Kernel::x()).sin();
    let shape = LatticeShape::new([64, 8]);
    let observed = Arc::new(Mutex::new(BTreeSet::new()));
    let rows = observed.clone();
    let stock = crate::codegen::platform_search_model();
    let model = stock.clone().observe(move |row| {
        rows.lock()
            .expect("row log poisoned")
            .insert(row.site.row());
    });
    let run = |m| emit::compile_rows_with_schedule(&kernel, shape, m).expect("training row");
    let measured = run(&model);
    let control = run(stock);
    assert_eq!(measured.code.as_bytes(), control.code.as_bytes());
    let rows = observed.lock().expect("row log poisoned");
    for row in [
        "calls.open",
        "costs.extraction.ready",
        "sweep.rows",
        "allocation.vector_reserve",
    ] {
        assert!(rows.contains(row), "missing {row} from {rows:?}");
    }
}

#[test]
fn only_extraction_can_erase_a_held_reference() {
    let body = Kernel::x().add(&Kernel::y()).sin();
    let caller = body.by_ref().mul(&Kernel::constant(7.));
    let shape = LatticeShape::new([13, 3]);
    let ordinary = Isa::Neon.guaranteed().search_model();
    let mut held = ordinary.clone();
    held.boundary.invoke = crate::search::runtime::tiles::invocation::Weights::ZERO;
    let held = held
        .reweighted([(("boundary.invoke", "calls"), 1)])
        .unwrap();
    let pricey = held
        .reweighted([(("boundary.invoke", "calls"), 1000)])
        .unwrap();
    let mut row =
        RowSearch::new(caller.term(), shape).with_oracle(&crate::codegen::linker::Resolver);
    for (policy, expected) in [(&pricey, false), (&held, true), (&pricey, false)] {
        row.bind_model(policy);
        let program = row.extract(None).expect("closed row");
        assert_eq!(program.term.0.at(program.term.1).names_a_kernel(), expected);
        assert!(
            !RowSearch::new(caller.term(), shape)
                .with_search(policy)
                .extract(None)
                .expect("flat row")
                .term
                .0
                .names_a_kernel()
        );
    }
    // When the whole term disappears there is no more call to price.
    let cancellation = body.by_ref().sub(&body);
    let mut row = RowSearch::new(cancellation.term(), shape)
        .with_oracle(&crate::codegen::linker::Resolver)
        .with_search(&held);
    let program = row.extract(None).unwrap();
    assert!(!program.term.0.at(program.term.1).names_a_kernel());
}

#[test]
fn aot_and_jit_keep_batch_calls_over_updated_captures() {
    let k = Uniform::new(5.);
    let x = Kernel::x();
    let y = Kernel::y();
    let body = Kernel::sum_over(64, |i| i.mul(&x).add(&k.kernel()));
    let caller = body.by_ref().at(y.add(&Kernel::constant(1.)), &x).add(&x);
    let extent = [16, 2];
    let shape = LatticeShape::new(extent);
    let term = RowSearch::new(caller.term(), shape)
        .with_oracle(&crate::codegen::linker::Resolver)
        .with_search(Isa::Neon.guaranteed().search_model())
        .extract(None)
        .unwrap()
        .term;
    assert!(term.0.at(term.1).names_a_kernel());
    let image = aot::compile(&caller, extent).unwrap();
    for tag in [
        crate::codegen::linker::IsaTag::Avx2,
        crate::codegen::linker::IsaTag::Avx512,
    ] {
        let x86 = image.tier_bytes(tag).unwrap();
        assert!(
            x86.len() > 4096,
            "{tag:?} AOT image must include a page-aligned batch callee"
        );
    }
    let neon = image
        .tier_bytes(crate::codegen::linker::IsaTag::Neon)
        .unwrap();
    // A direct BL in the outer function must land on a page-aligned
    // definition inside this very image.
    let calls = instruction_words(neon)
        .take(1024)
        .enumerate()
        .filter_map(|(at, word)| {
            if word >> 26 != 0b100101 {
                return None;
            }
            let pc = at * 4;
            let target = pc
                .checked_add_signed((((word as i32) << 6) >> 4) as isize)
                .unwrap();
            assert!(target > pc && target < neon.len() && target.is_multiple_of(4096));
            Some(target)
        })
        .collect::<Vec<_>>();
    assert!(!calls.is_empty());
    // The outer boundary alone owns x19..x28, LR, and q8..q15.
    // The ten transfers at entry must be undone before RET. A leaf
    // receives an independent argument area, not another outer frame.
    let words: Vec<_> = instruction_words(&neon[..calls[0]]).collect();
    assert_eq!(words[0], 0xd10003ff | (224 << 10));
    let ret = words
        .iter()
        .position(|&op| op == 0xd65f03c0)
        .expect("outer ret");
    assert_eq!(words[ret - 1], 0x910003ff | (224 << 10));
    for i in 0..10 {
        let op = words[1 + i];
        assert_eq!(words[ret - 11 + i], op | (1 << 22));
        let reg = op & 31;
        match i {
            0..=4 => assert_eq!(
                (reg, (op >> 10) & 31),
                (19 + 2 * i as u32, 20 + 2 * i as u32)
            ),
            5 => assert_eq!(reg, 30),
            _ => assert_eq!(
                (reg, (op >> 10) & 31),
                (8 + 2 * (i - 6) as u32, 9 + 2 * (i - 6) as u32)
            ),
        }
    }
    assert!(
        !words.contains(&(0xd10003ff | (576 << 10))),
        "fixed save-all frame"
    );
    let link = jit_cache::compile(&caller, shape).unwrap();
    for gain in [5.0_f32, -13.0] {
        let block = [gain];
        let ctx = [block.as_ptr()];
        let mut result = [0_f32; 32];
        assert_eq!(link.uniforms, [k.decl()]);
        assert!(link.buffers.is_empty());
        // SAFETY: context and output match the checked ABI.
        unsafe {
            link.kernel.call(ctx.as_ptr(), result.as_mut_ptr(), 16);
        }
        for (i, v) in result.into_iter().enumerate() {
            let expected = 2016.0 * (1 + i / 16) as f32 + 64.0 * gain + (i % 16) as f32;
            assert_eq!(v, expected);
        }
    }
}

#[test]
fn repeated_bindings_keep_both_choices_in_the_template() {
    use crate::search::runtime::tiles::invocation::Weights;
    use std::sync::{Arc, Mutex};
    let a = Uniform::new(3.);
    let b = Uniform::new(7.);
    let f = |v: &Uniform| Kernel::x().add(&v.kernel()).sin().by_ref();
    let caller = f(&a).sub(&f(&b));
    let shape = LatticeShape::new([13, 3]);
    let observed = Arc::new(Mutex::new(Vec::new()));
    let log = observed.clone();
    let mut policy = Isa::Neon
        .guaranteed()
        .search_model()
        .clone()
        .observe(move |obs| {
            let row = obs.site.row();
            if row == "boundary.template" || row == "boundary.separate" {
                log.lock().unwrap().push((row, obs.score));
            }
        });
    policy.boundary.invoke = Weights::ZERO;
    let mut row =
        RowSearch::new(caller.term(), shape).with_oracle(&crate::codegen::linker::Resolver);
    let pricey = policy
        .reweighted([(("boundary.invoke", "calls"), 1000)])
        .unwrap();
    for (model, expected) in [(&policy, true), (&pricey, false)] {
        row.bind_model(model);
        let program = row.extract(None).unwrap();
        assert_eq!(program.term.0.at(program.term.1).names_a_kernel(), expected);
    }
    let scores = observed.lock().unwrap();
    assert_eq!(scores.len(), 4);
    for pair in scores.as_chunks::<2>().0 {
        assert_eq!(
            (pair[0].0, pair[1].0),
            ("boundary.template", "boundary.separate")
        );
        assert!(pair[0].1 < pair[1].1);
    }
}

/// Execute the same input through batch subroutines and a flat entry.
/// A fractional origin and a partial final batch catch coordinate mistakes.
#[test]
fn batch_calls_preserve_inputs_lanes_and_the_caller() {
    let x = Kernel::x();
    let y = Kernel::y();
    let width = 13usize;
    let height = 3usize;
    let shape = LatticeShape::new([width as u32, height as u32]);
    let u = Uniform::new(3.0);
    let v = Uniform::new(7.0);
    let a = x.mul(&x).add(&y).add(&u.kernel());
    let b = y.mul(&v.kernel());
    let c = Kernel::sum_over(5, |i| x.add(i).mul(&y));
    let caller = a.by_ref().add(&b.by_ref()).mul(&c.by_ref()).add(&x);
    let flat = caller.linked();
    let mut arena = ExprArena::new();
    let r = arena.splice_term(caller.term());
    let (arena, r) = arena.relink(r, flat.buffers(), flat.uniforms());
    for tier in Isa::ALL {
        let target = tier.guaranteed();
        let (image, _) = super::super::RowEmitter {
            target,
            model: target.search_model(),
        }
        .machine(arena.term(r), shape, None)
        .unwrap();
        assert!(
            image.code.len() > 4096,
            "{tier:?} batch-called image must include page-aligned callees"
        );
        if tier == Isa::Neon {
            assert!(instruction_words(&image.code).any(|word| word >> 26 == 0b100101));
        }
    }
    let code = jit_cache::compile(&caller, shape).unwrap().kernel;
    let reference = compile_term(flat.term(), shape).unwrap().code;
    {
        let origin = [0.0_f32, 0.0];
        let block = flat
            .uniforms()
            .iter()
            .map(|d| d.default.unwrap())
            .collect::<Vec<_>>();
        let ctx = [block.as_ptr()];
        let run = |entry: &emit::CompiledKernel| {
            let mut dst = vec![f32::NAN; (width + 3) * height];
            // SAFETY: live uniform block, no tables and padded pitch.
            unsafe {
                entry.call(ctx.as_ptr(), dst.as_mut_ptr(), width + 3);
            }
            dst
        };
        let got_calls = run(&code);
        let got_ref = run(&reference);
        let pitch = width + 3;
        for row in 0..height {
            for col in 0..pitch {
                let idx = row * pitch + col;
                if col >= width {
                    // Untouched padding lanes remain exact NaN.
                    assert!(
                        got_calls[idx].is_nan(),
                        "calls clobbered padding ({col},{row})"
                    );
                    assert!(got_ref[idx].is_nan(), "ref clobbered padding ({col},{row})");
                    continue;
                }
                let x = f64::from(origin[0]) + col as f64;
                let y = f64::from(origin[1]) + row as f64;
                let expected = (x * x + 8.0 * y + 3.0) * (5.0 * x + 10.0) * y + x;
                assert_eq!(got_calls[idx].to_bits(), (expected as f32).to_bits());
                assert_eq!(got_ref[idx].to_bits(), (expected as f32).to_bits());
            }
        }
    }
}

#[test]
fn nested_definitions_bind_arguments_and_captures() {
    let gain = Uniform::new(2.);
    let k = crate::codegen::linker::nested(gain);
    let shape = LatticeShape::new([16, 2]);
    let model = crate::codegen::linker::held(crate::codegen::platform_search_model());
    let mut search = RowSearch::for_kernel(&k, shape).with_search(&model);
    for tier in Isa::ALL {
        let emitter = super::super::RowEmitter {
            target: tier.guaranteed(),
            model: &model,
        };
        let (machine, _) = emitter
            .rows(
                &mut search,
                (&k.link_signature().expanded).into(),
                super::super::RowScope::General,
            )
            .unwrap();
        assert!(machine.code.len() > 8192, "{tier:?}");
    }
    let selected = crate::codegen::schedule::Rows::independent(core::num::NonZeroU32::MIN, &model)
        .extract(&k, shape)
        .unwrap();
    let (arena, root) = std::sync::Arc::unwrap_or_clone(selected);
    let field = Kernel::from_parts(arena, root);
    let images = jit_cache::FrameImages::new(None);
    let entry = images.extracted(&field, shape).unwrap();
    assert!(entry.kernel.as_bytes().len() > 8192);
    assert!(std::sync::Arc::ptr_eq(
        &entry.kernel,
        &images.extracted(&field, shape).unwrap().kernel
    ));
    let link = super::super::compile_rows_with_schedule(&k, shape, &model).unwrap();
    for code in [&link.code, entry.kernel.as_ref()] {
        for value in [2., -5.] {
            let block = [value];
            let ctx = [block.as_ptr()];
            let mut out = [0_f32; 32];
            // SAFETY: one uniform, no tables, and two rows of sixteen samples.
            unsafe {
                code.call(ctx.as_ptr(), out.as_mut_ptr(), 16);
            }
            for (i, v) in out.into_iter().enumerate() {
                assert_eq!(
                    v,
                    4032. * (i % 16) as f32 + 496. * (1 + i / 16) as f32 + 2016. + 160. * value
                );
            }
        }
    }
}
