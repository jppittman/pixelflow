//! Inspect the experimental tile and application search on real shader inputs.
use pixelflow_core::{Kernel, Uniform, lattice::materialize::Plan};
use pixelflow_graphics::render::{Pixel, color::PlatformPixel, packed::packed_kernel};
use pixelflow_ir::{ExprArena, ExprData, ExprId, KernelStore, OpKind};
use pixelflow_pipeline::shader_bench::*;
#[path = "../../pixelflow-runtime/examples/foldlight/art.rs"]
mod art;
#[path = "../../pixelflow-runtime/examples/foldlight/game.rs"]
#[expect(
    dead_code,
    reason = "the probe imports the real scene without running game input or physics"
)]
mod game;
const PARAMETERS: usize = 11;
const FRAME: [u32; 2] = [1920, 1080];

// Recover table functions of two bucket indices before algebraic rewrites.
// Only admit a cut if expanding it reconstructs the exact input DAG.
fn outline(a: &ExprArena, root: ExprId) -> (ExprArena, ExprId) {
    let mut caller = ExprArena::new();
    let mut cuts = vec![];
    for gather in a.dag().iter().filter(|n| n.kind() == OpKind::Gather) {
        let id = a.id_of(gather);
        let mut pending = vec![gather];
        let mut seen = a.dag().side_table(false);
        let mut args = vec![];
        while let Some(i) = pending.pop() {
            if std::mem::replace(&mut seen[i], true) {
                continue;
            }
            if i.kind() == OpKind::Floor {
                args.push(i);
                continue;
            }
            pending.extend(i.children());
        }
        let [x, y] = args.as_slice() else {
            continue;
        };
        let (x, y) = (a.id_of(*x), a.id_of(*y));
        let mut body = ExprArena::new();
        let replacements = [(x, body.push_var(0)), (y, body.push_var(1))];
        let r = body.splice_replacing(a, id, &replacements);
        if !body.uniforms().is_empty() {
            continue;
        }
        let key = KernelStore::intern(&Kernel::from_parts(body, r));
        let x = caller.splice(a, x);
        let y = caller.splice(a, y);
        let call = caller.push_apply(key, x, y);
        cuts.push((id, call));
    }
    let output = caller.splice_replacing(a, root, &cuts);
    let (expanded, r) = pixelflow_ir::passes::expand_refs_owned(&caller, output);
    let (expanded, r) = expanded.relink(r, a.buffers(), a.uniforms());
    assert!(
        expanded.subtree_eq(r, a, root),
        "outline changed expression"
    );
    (caller, output)
}
// Time a single worker on the unbaked field with the starting pose fixed.
fn compare_strips(
    k: &Kernel,
    link: &ExprArena,
    eager: pixelflow_codegen::emit::CompiledKernel,
    choices: &[pixelflow_search::runtime::tiles::ApplicationPlan],
) {
    let [w, h] = FRAME.map(|n| n as usize);

    let mut ctx: Vec<_> = link
        .buffers()
        .iter()
        .map(|b| {
            let data = k
                .buffer_data()
                .find(|(id, _)| *id == b.id)
                .expect("bound table")
                .1;
            assert_eq!(data.len(), b.width as usize * b.height as usize);
            data.as_ptr()
        })
        .collect();
    let mut origin = [0.5f32; 2];
    let mut values = vec![0.; 1 + link.uniforms().len()];
    let inputs = ctx.len();
    ctx.resize(inputs + 2, std::ptr::null());
    let mut cases: Vec<_> = choices
        .iter()
        .map(|c| ("search", c.plan.tile, &c.plan))
        .collect();
    for c in &choices[1..] {
        cases.push(("traversal only", c.plan.tile, &choices[0].plan));
    }
    let mut programs: Vec<_> = cases
        .iter()
        .map(|&(_, tile, p)| {
            assert_eq!(tile[1], FRAME[1]);
            assert!(w.is_multiple_of(tile[0] as usize));
            assert!(p.axes.len() <= 1 && p.axes.iter().all(|&axis| axis == 0));
            let mut slots = p.arena.uniforms()[..p.axes.len()].to_vec();
            slots.extend_from_slice(link.uniforms());
            let (a, r) = p.arena.relink(p.root, link.buffers(), &slots);
            pixelflow_codegen::jit_cache::FrameImages::new(None)
                .profile_extracted(a.term(r), pixelflow_ir::LatticeShape::new(tile))
                .expect("strip emission")
                .code
        })
        .collect();
    programs.insert(0, eager);
    cases.insert(0, ("eager", FRAME, &choices[0].plan));
    let mut reference = vec![0u32; w * h];
    let mut pixels = reference.clone();
    let mut times = vec![vec![]; programs.len()];
    const SAMPLES: usize = 15;
    for pass in 0..=SAMPLES {
        for offset in 0..programs.len() {
            let i = (pass + offset) % programs.len();
            let (label, tile, p) = cases[i];
            let width = tile[0] as usize;
            for (v, d) in values[p.axes.len()..].iter_mut().zip(link.uniforms()) {
                *v = d.default.expect("a searched shader's argument has a value");
            }
            let start = std::time::Instant::now();
            for x in (0..w).step_by(width) {
                origin[0] = x as f32 + 0.5;
                if !p.axes.is_empty() {
                    values[0] = (x / width) as f32;
                }
                ctx[inputs] = values.as_ptr();
                ctx[inputs + 1] = origin.as_ptr();
                let dst = &mut pixels[x..][..(h - 1) * w + width];
                // SAFETY: the table lengths and slots are checked above. All pointers
                // remain live, and each output slice covers exactly this strip at pitch w.
                unsafe { programs[i].call(ctx.as_ptr(), dst.as_mut_ptr().cast(), w) }
            }
            let ms = start.elapsed().as_secs_f64() * 1000.;
            if pass > 0 {
                times[i].push(ms);
                continue;
            }
            if i == 0 {
                reference.copy_from_slice(&pixels);
            }
            let changed = pixels
                .iter()
                .zip(&reference)
                .filter(|(x, y)| x != y)
                .count();
            let max_delta = pixels
                .iter()
                .zip(&reference)
                .flat_map(|(x, y)| {
                    x.to_ne_bytes()
                        .into_iter()
                        .zip(y.to_ne_bytes())
                        .map(|(a, b)| a.abs_diff(b))
                })
                .max()
                .expect("nonempty frame");
            println!(
                "{label} width {width} differing pixels {changed}, max channel delta {max_delta}"
            );
        }
    }
    for ((label, tile, _), mut samples) in cases.into_iter().zip(times) {
        samples.sort_by(f64::total_cmp);
        println!(
            "{label} width {} median {:.3} ms",
            tile[0],
            samples[samples.len() / 2]
        );
    }
}
/// The kernel's term in an arena of its own.
fn owned(kernel: &Kernel) -> (ExprArena, ExprId) {
    let mut arena = ExprArena::new();
    let root = arena.splice_term(kernel.term());
    (arena, root)
}

fn report(name: &str, k: &Kernel, (a, root): (&ExprArena, ExprId)) {
    let (expanded, r) = pixelflow_ir::passes::expand_refs_owned(a, root);
    let (expanded, r) = expanded.compact(r);
    let floors = a
        .dag()
        .iter()
        .filter(|n| matches!((n.get(), n.child_count()), (ExprData::Op(OpKind::Floor), 1)))
        .count();
    let shape = pixelflow_ir::LatticeShape::new(FRAME);
    let live = pixelflow_search::runtime::optimize_runtime(a.term(root), shape).expect("live");
    let emit = |src: &pixelflow_ir::ExprArena, id| {
        let (src, id) = src.relink(id, expanded.buffers(), expanded.uniforms());
        pixelflow_codegen::jit_cache::FrameImages::new(None)
            .profile_extracted(src.term(id), shape)
            .expect("emission")
            .code
    };
    let baseline = emit(&live.0, live.1);
    let eager =
        pixelflow_search::runtime::optimize_runtime(expanded.term(r), shape).expect("eager");
    let eager_code = emit(&eager.0, eager.1);
    println!(
        "{name} production {} eager {} same {}",
        baseline.as_bytes().len(),
        eager_code.as_bytes().len(),
        baseline.as_bytes() == eager_code.as_bytes()
    );
    let choices = pixelflow_search::runtime::tiles::applications(a, root, FRAME);
    let full = &choices[0];
    let new = emit(&full.plan.arena, full.plan.root);
    if choices.len() > 1 || full.calls > 0 {
        for choice in &choices {
            println!(
                "  tile {:?} held {}/{} estimated work {}",
                choice.plan.tile, choice.held, choice.calls, choice.plan.cost
            );
            for &key in &choice.retained_callees {
                let callee = KernelStore::resolve(key).expect("retained body");
                let (body, r) = owned(&callee.linked());
                println!(
                    "    {}",
                    body.display(r)
                        .to_string()
                        .chars()
                        .take(140)
                        .collect::<String>()
                );
            }
        }
    }

    let best = choices.iter().min_by_key(|p| p.plan.cost).expect("plan");
    println!(
        "{name:26} floors {floors} plans {} best {:?} held {}/{} full-frame bytes identical={}",
        choices.len(),
        best.plan.tile,
        best.held,
        best.calls,
        new.as_bytes() == baseline.as_bytes()
    );
    if choices.len() > 1 || full.calls > 0 {
        assert_eq!(
            new.as_bytes(),
            baseline.as_bytes(),
            "full-frame comparison needs matching baselines"
        );
        compare_strips(k, &expanded, eager_code, &choices);
    }
}
fn main() {
    let shifts = PlatformPixel::packed_shifts().expect("platform shifts");
    let g = game::Game::new(0);
    let c = art::scene(
        FRAME,
        [g.x, g.feet, g.offset, 0., 0., g.facing, 0., 0., 0., 1., 1.]
            .map(|v| Uniform::new(v).kernel()),
    );
    let k = packed_kernel(&c, shifts);
    #[cfg(feature = "metal-schedule-bench")]
    {
        let compare = |name: &str, field: &Kernel| {
            pixelflow_codegen::metal_bench::compare_pixels(
                name,
                field,
                pixelflow_ir::LatticeShape::new(FRAME),
            )
            .expect("Metal comparison")
        };
        compare("foldlight", &k);
        compare("foldlight baked", &Plan::discover(&k).pixel_program(FRAME));
        let c = pixelflow_graphics::render::psychedelic::channels(1920, 1080, Uniform::new(0.));
        compare("psychedelic", &packed_kernel(&c.into(), shifts));
        for name in SHADERTOY_KERNEL_NAMES.into_iter().chain(NAMED_KERNEL_NAMES) {
            let field = named_kernel(name).expect("registered shader");
            compare(
                name,
                &field
                    .abs()
                    .min(&Kernel::constant(1.))
                    .mul(&Kernel::constant(255.))
                    .trunc_to_int()
                    .into_kernel(),
            );
        }
    }
    let (arena, root) = owned(&k);
    report("foldlight", &k, (&arena, root));
    let (expanded, r) = owned(&k.linked());
    let (expanded, r) = expanded.compact(r);
    let (a, r) = outline(&expanded, r);
    report("foldlight outlined", &k, (&a, r));
    let report = |name: &str, k: Kernel| {
        let (arena, root) = owned(&k);
        report(name, &k, (&arena, root));
    };
    report("foldlight baked", Plan::discover(&k).pixel_program(FRAME));
    let c = pixelflow_graphics::render::psychedelic::channels(1920, 1080, Uniform::new(0.));
    report("psychedelic", packed_kernel(&c.into(), shifts));
    for name in SHADERTOY_KERNEL_NAMES.into_iter().chain(NAMED_KERNEL_NAMES) {
        report(name, named_kernel(name).expect("registered shader"));
    }
}
