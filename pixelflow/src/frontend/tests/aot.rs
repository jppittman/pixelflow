//! End-to-end tests for the direct `.pf` AOT frontend (`compile_pf_source`).
//!
//! These tests compile plain `.pf` source strings directly into
//! `crate::ir::Kernel`s in memory — parse -> sema -> lower -> optimize —
//! without touching `proc_macro` or emitting Rust tokens.

use crate::frontend::aot::{
    ConstVal, EntryOutput, ParamDescriptor, ParamType, RecordSchema, UniformDescriptor,
    UniformKind, compile_pf_source,
};
use crate::frontend::macro_tier;
use crate::ir::{ExprData, Identity, OpKind};

#[test]
fn compiles_pf_items_module_end_to_end_with_optimization() {
    let source = r#"
        pub struct Bounds {
            pub x0: f32,
            pub y0: f32,
        }

        pub const UNIT: f32 = 1.0;
        const RINGS: usize = 3;

        fn dist(x: f32, y: f32, cx: f32, cy: f32) -> f32 {
            let dx = x - cx;
            let dy = y - cy;
            (dx * dx + dy * dy).sqrt()
        }

        pub fn circle(b: Bounds, r: f32, count: usize) -> f32 {
            let d = dist(X, Y, b.x0, b.y0) - r;
            let acc = (0..count)
                .map(|i| if d < (i as f32) + UNIT { UNIT } else { 0.0 })
                .sum();
            acc + (0..RINGS).map(|i| i as f32).sum()
        }
    "#;

    let module = compile_pf_source(source, macro_tier()).expect("valid .pf module compiles");

    assert_eq!(
        module.records,
        vec![RecordSchema {
            name: "Bounds".to_string(),
            fields: vec!["x0".to_string(), "y0".to_string()],
        }]
    );
    assert_eq!(module.consts.len(), 2);
    assert_eq!(module.consts[0].name, "UNIT");
    assert!(module.consts[0].is_pub);
    assert_eq!(module.consts[0].value, ConstVal::F32(1.0));
    assert_eq!(module.consts[1].name, "RINGS");
    assert!(!module.consts[1].is_pub);
    assert_eq!(module.consts[1].value, ConstVal::Usize(3));

    assert_eq!(module.entries.len(), 1);
    let entry = module.entry("circle").expect("circle entry present");
    assert_eq!(
        entry.params,
        vec![
            ParamDescriptor {
                name: "b".to_string(),
                ty: ParamType::Record("Bounds".to_string()),
            },
            ParamDescriptor {
                name: "r".to_string(),
                ty: ParamType::F32,
            },
            ParamDescriptor {
                name: "count".to_string(),
                ty: ParamType::Usize,
            },
        ]
    );
    assert_eq!(
        entry.uniforms,
        vec![
            UniformDescriptor {
                slot: 0,
                kind: UniformKind::RecordField {
                    param: "b".to_string(),
                    field: "x0".to_string(),
                },
            },
            UniformDescriptor {
                slot: 1,
                kind: UniformKind::RecordField {
                    param: "b".to_string(),
                    field: "y0".to_string(),
                },
            },
            UniformDescriptor {
                slot: 2,
                kind: UniformKind::Param("r".to_string()),
            },
            UniformDescriptor {
                slot: 3,
                kind: UniformKind::Count("count".to_string()),
            },
        ]
    );

    let kernel = entry.kernel().expect("scalar f32 entry yields a Kernel");
    assert!(matches!(entry.output, EntryOutput::F32(_)));
    assert_eq!(kernel.uniforms().len(), 4);
}

#[test]
fn optimizer_rewrites_pf_kernel_while_identity_preserves_shape() {
    let source = "pub fn fma_candidate(z: f32) -> f32 { X * Y + z }";

    let raw = compile_pf_source(source, Identity).expect("raw .pf compiles");
    let opt = compile_pf_source(source, macro_tier()).expect("optimized .pf compiles");

    let raw_kernel = raw.entry("fma_candidate").unwrap().kernel().unwrap();
    let opt_kernel = opt.entry("fma_candidate").unwrap().kernel().unwrap();

    // Both preserve the declared uniform count.
    assert_eq!(raw_kernel.uniforms().len(), 1);
    assert_eq!(opt_kernel.uniforms().len(), 1);

    let has_mul_add = |kernel: &crate::ir::Kernel| {
        let term = kernel.term();
        term.node()
            .descendants()
            .any(|node| matches!(*node, ExprData::Op(OpKind::MulAdd)))
    };

    assert!(!has_mul_add(raw_kernel), "Identity must not fuse X * Y + z");
    assert!(
        has_mul_add(opt_kernel),
        "macro_tier() should fuse X * Y + z into MulAdd"
    );
}

#[test]
fn compiles_pf_closure_record_and_word_entries() {
    let closure = compile_pf_source("|a: f32, b: f32| X * a + Y * b", Identity)
        .expect("closure .pf compiles");
    assert_eq!(closure.entries.len(), 1);
    assert_eq!(closure.entries[0].name, None);
    assert_eq!(closure.entries[0].uniforms.len(), 2);
    assert_eq!(closure.entries[0].kernel().unwrap().uniforms().len(), 2);

    let record_src = r#"
        pub struct Pair { pub lo: f32, pub hi: f32 }
        pub fn bounds(offset: f32) -> Pair {
            Pair { lo: X - offset, hi: Y + offset }
        }
    "#;
    let record_mod = compile_pf_source(record_src, Identity).expect("record .pf compiles");
    let bounds = record_mod.entry("bounds").expect("bounds entry");
    assert!(bounds.kernel().is_none());
    match &bounds.output {
        EntryOutput::Record { name, fields } => {
            assert_eq!(name, "Pair");
            assert_eq!(fields.len(), 2);
            assert_eq!(fields[0].0, "lo");
            assert_eq!(fields[1].0, "hi");
            assert_eq!(fields[0].1.uniforms().len(), 1);
            assert_eq!(fields[1].1.uniforms().len(), 1);
        }
        _ => panic!("expected EntryOutput::Record"),
    }

    let word_src = r#"
        pub fn pack(r: f32) -> u32 {
            (r * 255.0).clamp(0.0, 255.0).trunc_to_int()
        }
    "#;
    let word_mod = compile_pf_source(word_src, Identity).expect("word .pf compiles");
    let pack = word_mod.entry("pack").expect("pack entry");
    assert!(matches!(pack.output, EntryOutput::U32(_)));
    assert_eq!(pack.kernel().unwrap().uniforms().len(), 1);
}

#[test]
fn refuses_invalid_and_host_only_pf_sources() {
    // Lex error
    assert!(compile_pf_source("pub fn bad() -> f32 { \"unterminated }", Identity).is_err());

    // Semantic type error: mask used as number
    let err = compile_pf_source("pub fn bad() -> f32 { (X < Y) + 1.0 }", Identity)
        .err()
        .expect("type error must fail");
    assert!(!err.message().is_empty());

    // Higher-order kernel parameter cannot be lowered standalone
    let err = compile_pf_source(
        "pub fn apply(k: impl Fn(f32, f32) -> f32) -> f32 { k(X, Y) }",
        Identity,
    )
    .err()
    .expect("higher-order entry must fail standalone lowering");
    assert!(err.message().contains("kernel"), "{}", err.message());

    // Host library-field return type cannot be lowered standalone
    let err = compile_pf_source("pub fn shade() -> Rgba { 0 }", Identity)
        .err()
        .expect("library field return type must fail standalone lowering");
    assert!(err.message().contains("library field"), "{}", err.message());
}
