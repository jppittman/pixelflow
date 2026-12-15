//! Telemetry dumper, stage 3 (docs/results/2026-09-01-rule-order-real-kernels.md):
//! write the 12 `shader_bench` kernels and the psychedelic shader kernel to
//! the same text arena-dump format `pixelflow-core`'s and
//! `pixelflow-graphics`'s dumpers use, so
//! `pixelflow-search/src/runtime.rs`'s rule-order harness can load them
//! alongside the cell-grid and glyph dumps and replay the exact production
//! saturation sequence on them, under every rule-order arm.
//!
//! Use the live kernel definitions. The scalar psychedelic probe sums RGB.
use pixelflow_graphics::render::psychedelic;
use pixelflow_ir::arena::ExprNode;
use pixelflow_ir::{ExprArena, ExprId, Uniform};
use pixelflow_pipeline::shader_bench::{SHADERTOY_KERNEL_NAMES, named_shadertoy_kernel};

fn dump_arena(arena: &ExprArena, root: ExprId, name: &str, path: &std::path::Path) {
    use pixelflow_ir::key::canonical;
    use std::fmt::Write as _;
    let len = arena.len();
    let mut reachable = vec![false; len];
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if std::mem::replace(&mut reachable[id.0 as usize], true) {
            continue;
        }
        stack.extend(arena.children(id));
    }
    let mut out = String::new();
    writeln!(out, "# pixelflow arena dump v1").expect("fmt");
    writeln!(out, "name {name}").expect("fmt");
    // Every kernel dumped by this file is pure arithmetic — no buffers.
    assert!(
        arena.buffers().is_empty(),
        "{name}: unexpected buffer in a shader/psychedelic kernel"
    );
    for decl in arena.uniforms() {
        writeln!(out, "uni {}", decl.default.to_bits()).expect("fmt");
    }
    let mut dense: Vec<u32> = vec![u32::MAX; len];
    let mut next = 0u32;
    let d = |dense: &[u32], id: ExprId| -> u32 {
        let v = dense[id.0 as usize];
        assert_ne!(v, u32::MAX, "child dumped before parent");
        v
    };
    for idx in 0..len {
        if !reachable[idx] {
            continue;
        }
        let id = ExprId(idx as u32);
        match arena.node(id) {
            ExprNode::Var(i) => writeln!(out, "V {i}"),
            ExprNode::Const(v) => writeln!(out, "C {}", v.bits()),
            ExprNode::Buffer(b) => writeln!(out, "B {}", b.0),
            ExprNode::Uniform(u) => writeln!(out, "Un {}", u.0),
            ExprNode::Unary(k, a) => writeln!(out, "U {k:?} {}", d(&dense, a)),
            ExprNode::Binary(k, a, b) => {
                writeln!(out, "Bi {k:?} {} {}", d(&dense, a), d(&dense, b))
            }
            ExprNode::Ternary(k, a, b, c) => writeln!(
                out,
                "T {k:?} {} {} {}",
                d(&dense, a),
                d(&dense, b),
                d(&dense, c)
            ),
            other => panic!("{name}: unsupported node in dump: {other:?}"),
        }
        .expect("fmt");
        dense[idx] = next;
        next += 1;
    }
    writeln!(out, "root {}", d(&dense, root)).expect("fmt");
    std::fs::write(path, out).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
    let (loaded_name, loaded, loaded_root) = pixelflow_search::arena_corpus::load_arena_dump(path);
    assert_eq!(loaded_name, name);
    // Replay mints fresh uniform identities. Check structure and values in
    // canonical slot order, independent of those process-local identities.
    let original = canonical(arena, root);
    let replay = canonical(&loaded, loaded_root);
    assert_eq!(
        original.key, replay.key,
        "{name}: replay changed the kernel"
    );
    assert!(
        original
            .uniforms
            .iter()
            .map(|u| u.default.to_bits())
            .eq(replay.uniforms.iter().map(|u| u.default.to_bits())),
        "{name}: replay changed the uniform defaults"
    );
}

fn reachable_count(arena: &ExprArena, root: ExprId) -> usize {
    let len = arena.len();
    let mut seen = vec![false; len];
    let mut stack = vec![root];
    let mut n = 0;
    while let Some(id) = stack.pop() {
        if std::mem::replace(&mut seen[id.0 as usize], true) {
            continue;
        }
        n += 1;
        stack.extend(arena.children(id));
    }
    n
}

#[test]
#[ignore = "telemetry dumper: PIXELFLOW_TELEMETRY_DIR=<dir> cargo test -p pixelflow-pipeline --release --test shader_and_psychedelic_arena_dump -- --ignored"]
fn dump_shader_and_psychedelic_arenas() {
    let dir = std::path::PathBuf::from(
        std::env::var("PIXELFLOW_TELEMETRY_DIR").expect("PIXELFLOW_TELEMETRY_DIR must be set"),
    );
    std::fs::create_dir_all(&dir).expect("create dump dir");

    let mut dumped = 0usize;
    for name in SHADERTOY_KERNEL_NAMES {
        let kernel = named_shadertoy_kernel(name)
            .unwrap_or_else(|| panic!("{name}: not found in shader_bench"));
        let mut arena = ExprArena::new();
        let root = arena.splice_term(kernel.term());
        let dump_name = format!("shader:{name}");
        let path = dir.join(format!("shader_{name}.arena"));
        println!(
            "{dump_name}: {} reachable nodes -> {}",
            reachable_count(&arena, root),
            path.display()
        );
        dump_arena(&arena, root, &dump_name, &path);
        dumped += 1;
    }

    let [r, g, b, _] = psychedelic::channels(800, 600, Uniform::new(1.0));
    let kernel = r.add(&g).add(&b);
    let mut arena = ExprArena::new();
    let root = arena.splice_term(kernel.term());
    let path = dir.join("psychedelic.arena");
    println!(
        "psychedelic: {} reachable nodes -> {}",
        reachable_count(&arena, root),
        path.display()
    );
    dump_arena(&arena, root, "psychedelic", &path);
    dumped += 1;

    assert_eq!(dumped, SHADERTOY_KERNEL_NAMES.len() + 1);
    println!(
        "dumped {dumped} shader/psychedelic arenas to {}",
        dir.display()
    );
}
