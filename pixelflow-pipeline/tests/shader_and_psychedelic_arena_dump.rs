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
use pixelflow_ir::{ExprArena, ExprData, ExprId, Node, SideTable, Uniform};
use pixelflow_pipeline::shader_bench::{SHADERTOY_KERNEL_NAMES, named_shadertoy_kernel};

fn dump_arena(arena: &ExprArena, root: ExprId, name: &str, path: &std::path::Path) {
    use std::fmt::Write as _;
    let dag = arena.dag();
    let mut reachable = dag.side_table(false);
    for n in arena.at(root).descendants() {
        reachable[n] = true;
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
        writeln!(
            out,
            "uni {}",
            decl.default
                .expect("a dumped argument has a value")
                .to_bits()
        )
        .expect("fmt");
    }
    let mut dense = dag.side_table(u32::MAX);
    let mut next = 0u32;
    let d = |dense: &SideTable<u32>, n: Node<'_, ExprData>| -> u32 {
        let v = dense[n];
        assert_ne!(v, u32::MAX, "child dumped before parent");
        v
    };
    for n in dag.iter() {
        if !reachable[n] {
            continue;
        }
        let kids = n.kids();
        match (n.get(), &*kids) {
            (ExprData::Var(i), _) => writeln!(out, "V {i}"),
            (ExprData::Const(pixelflow_ir::Lit::Int(v)), _) => writeln!(out, "I {v}"),
            (ExprData::Const(v), _) => writeln!(out, "C {}", v.bits()),
            (ExprData::Buffer(b), _) => writeln!(out, "B {}", b.0),
            (ExprData::Uniform(u), _) => writeln!(out, "Un {}", u.0),
            (ExprData::Op(k), &[a]) => writeln!(out, "U {k:?} {}", d(&dense, a)),
            (ExprData::Op(k), &[a, b]) => {
                writeln!(out, "Bi {k:?} {} {}", d(&dense, a), d(&dense, b))
            }
            (ExprData::Op(k), &[a, b, c]) => writeln!(
                out,
                "T {k:?} {} {} {}",
                d(&dense, a),
                d(&dense, b),
                d(&dense, c)
            ),
            (other, _) => panic!("{name}: unsupported node in dump: {other:?}"),
        }
        .expect("fmt");
        dense[n] = next;
        next += 1;
    }
    writeln!(out, "root {}", d(&dense, arena.at(root))).expect("fmt");
    std::fs::write(path, out).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
    let (loaded_name, loaded, loaded_root) = pixelflow_search::arena_corpus::load_arena_dump(path);
    assert_eq!(loaded_name, name);
    // Replay mints fresh uniform identities. Check structure and values in
    // canonical slot order, independent of those process-local identities.
    let original = arena.term(root).canonical();
    let replay = loaded.term(loaded_root).canonical();
    assert_eq!(
        original.key, replay.key,
        "{name}: replay changed the kernel"
    );
    assert!(
        original
            .uniforms
            .iter()
            .map(|u| u.default.map(f32::to_bits))
            .eq(replay.uniforms.iter().map(|u| u.default.map(f32::to_bits))),
        "{name}: replay changed the uniform defaults"
    );
}

fn reachable_count(arena: &ExprArena, root: ExprId) -> usize {
    arena.at(root).node_count()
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
