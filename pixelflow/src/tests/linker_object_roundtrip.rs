//! End-to-end integration tests for `.o` emission, `.dylib`/`.so` linking,
//! `dlopen`/`dlsym` (`RTLD_NODELETE`) loading, dynamic execution, static
//! inlining, version-mismatch rejection, opaque units, and cross-format headers.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::codegen::aot;
use crate::codegen::jit_cache;
use crate::codegen::linker::{
    ABI_MAGIC, ABI_VERSION, ABI_VERSION_TAG, AbiKind, AbiStage, AbiVersion, CEntryPoint, CManifest,
    DynamicLinker, ExportBinding, ExtentSpec, ExternalKernelDesc, FLAG_HAS_COST_MATRIX,
    FLAG_HAS_FACTORIZATION, FLAG_HAS_IR_BODY, InliningLinker, IsaTag, KERNEL_CODE_ALIGN, KernelFn,
    LinkRegistry, LinkerError, ObjectArch, ObjectCodeEntry, ObjectFormat, ObjectTarget, ObjectUnit,
    PortableKey, StaticLinkScope, StaticLinker, UnitMetadata, emit_object, encode_metadata,
    link_shared_object, load_shared_object, register_manifest, write_object,
};
use crate::ir::arena::{ExprArena, UniformDecl, UniformIdentity};
use crate::ir::kind::OpKind;
use crate::ir::{Kernel, KernelStore, LatticeShape};

fn host_target() -> ObjectTarget {
    ObjectTarget {
        format: match std::env::consts::OS {
            "macos" => ObjectFormat::MachO,
            _ => ObjectFormat::Elf,
        },
        arch: match std::env::consts::ARCH {
            "aarch64" => ObjectArch::AArch64,
            _ => ObjectArch::X86_64,
        },
    }
}

fn shared_ext(format: ObjectFormat) -> &'static str {
    match format {
        ObjectFormat::MachO => "dylib",
        ObjectFormat::Elf => "so",
    }
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("pixelflow_linker_test_{label}_{pid}_{id}"));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if let Err(err) = std::fs::remove_dir_all(&self.path) {
            eprintln!("failed to clean up temp dir {}: {err}", self.path.display());
        }
    }
}

/// Build a kernel with coordinates and two uniforms:
/// `sqrt(abs(x * scale + y * 0.5 + bias) + 1.0)`.
///
/// Includes floating-point constants so AArch64 `AdrpAdd` constant-pool
/// addressing (and therefore 4 KiB code alignment) is exercised on real code.
fn make_uniform_kernel() -> Kernel {
    let mut arena = ExprArena::new();
    let u_scale = arena.declare_uniform(UniformDecl {
        id: UniformIdentity::mint(),
        default: Some(1.25),
    });
    let u_bias = arena.declare_uniform(UniformDecl {
        id: UniformIdentity::mint(),
        default: Some(3.5),
    });
    let x = arena.push_var(0);
    let y = arena.push_var(1);
    let scale = arena.push_uniform(u_scale);
    let bias = arena.push_uniform(u_bias);
    let half = arena.push_const(0.5);
    let one = arena.push_const(1.0);

    let sx = arena.push_binary(OpKind::Mul, x, scale);
    let hy = arena.push_binary(OpKind::Mul, y, half);
    let sum = arena.push_binary(OpKind::Add, sx, hy);
    let shifted = arena.push_binary(OpKind::Add, sum, bias);
    let mag = arena.push_unary(OpKind::Abs, shifted);
    let pos = arena.push_binary(OpKind::Add, mag, one);
    let root = arena.push_unary(OpKind::Sqrt, pos);
    Kernel::from_parts(arena, root)
}

#[test]
fn dynamic_link_and_static_inlining_roundtrip_bit_exact() {
    let extent = [16u32, 8u32];
    let shape = LatticeShape::new(extent);
    let width = extent[0] as usize;
    let height = extent[1] as usize;

    let target = host_target();
    let format = target.format;
    let arch = target.arch;

    let kernel = make_uniform_kernel();
    let aot_artifact = crate::Lattice::new(extent)
        .on(aot::Targets)
        .compile(&kernel)
        .expect("aot::compile succeeds");
    let static_artifact = aot_artifact.to_static_artifact(&kernel);
    let unit_spec = ObjectUnit::from_static_artifact(
        static_artifact.clone(),
        aot_artifact.digest,
        aot_artifact.code_entries(arch),
    );

    let dir = TempDir::new("roundtrip");
    let obj_path = dir.path.join("kernel.o");
    let dylib_path = dir.path.join(format!("libkernel.{}", shared_ext(format)));

    write_object(&obj_path, target, &[unit_spec]).expect("write .o");
    link_shared_object(target, &obj_path, &dylib_path).expect("link shared object");

    // Loading into an isolated `LinkRegistry::new()` populates only that registry
    // (never leaking into `LinkRegistry::global()`).
    let isolated = LinkRegistry::new();
    // SAFETY: `dylib_path` was just emitted and linked by this test from trusted AOT code.
    let isolated_loaded =
        unsafe { load_shared_object(&dylib_path, &isolated) }.expect("load into isolated registry");
    assert_eq!(isolated_loaded.len(), 1);
    assert!(isolated.lookup_compiled_kernel(&kernel, shape).is_some());
    assert!(
        LinkRegistry::global()
            .lookup_compiled_kernel(&kernel, shape)
            .is_none(),
        "isolated LinkRegistry::new() must not pollute LinkRegistry::global()"
    );

    // Loading into `LinkRegistry::global()` makes the shared object visible to
    // both `LinkRegistry::global()` and `jit_cache::compile`.
    let registry = LinkRegistry::global();
    // SAFETY: `dylib_path` was just emitted and linked by this test from trusted AOT code.
    let loaded =
        unsafe { load_shared_object(&dylib_path, registry) }.expect("load shared object globally");
    assert_eq!(loaded.len(), 1);
    let unit = &loaded[0].unit;
    assert_eq!(
        unit.contract.portable_key,
        static_artifact.contract.portable_key
    );
    assert!(unit.body.is_some());
    assert!(unit.kernel_ref.body().is_some());

    // (a) Dynamic link test: `load_shared_object_global` installed the loaded
    // `.dylib`/`.so` entry into `LinkRegistry::global()`, served by `jit_cache::compile`.
    let uniforms = [2.25f32, -1.75f32];
    let ctx = [uniforms.as_ptr()];

    let linked_cached = jit_cache::compile(&kernel, shape).expect("jit_cache::compile");
    let mut out_cached = vec![0.0f32; width * height];
    // SAFETY: `ctx` holds `[uniforms]` and `out_cached` has `width * height` elements.
    unsafe {
        linked_cached
            .kernel
            .call(ctx.as_ptr(), out_cached.as_mut_ptr());
    }

    // Compare against a freshly JIT-compiled baseline at `[width, height + 1]`.
    let baseline_shape = LatticeShape::new([extent[0], extent[1] + 1]);
    let jit_baseline = jit_cache::compile(&kernel, baseline_shape).expect("jit_cache::compile");
    let mut out_jit = vec![0.0f32; width * (height + 1)];
    // SAFETY: `ctx` and `out_jit` satisfy `CompiledKernel::call` bounds for `baseline_shape`.
    unsafe {
        jit_baseline.kernel.call(ctx.as_ptr(), out_jit.as_mut_ptr());
    }

    for i in 0..(width * height) {
        assert_eq!(
            out_cached[i].to_bits(),
            out_jit[i].to_bits(),
            "LinkRegistry::global() linked mismatch at pixel {i}: {} vs {}",
            out_cached[i],
            out_jit[i]
        );
    }

    // (b) Static link (inlining) test: compose the loaded unit's decoded WireIr
    // (`KernelRef`) into a larger kernel, inline with `InliningLinker`, JIT-run,
    // and assert bit-exact parity with an equivalent direct kernel.
    let loaded_ref = unit.kernel_ref.clone();
    let mut composed_arena = ExprArena::new();
    let x = composed_arena.push_var(0);
    let y = composed_arena.push_var(1);
    let r = composed_arena.push_ref(loaded_ref.clone());
    let two = composed_arena.push_const(2.0);
    let scaled = composed_arena.push_binary(OpKind::Mul, r, two);
    let applied = composed_arena.push_apply(loaded_ref, y, x);
    let composed_root = composed_arena.push_binary(OpKind::Add, scaled, applied);
    assert!(composed_arena.names_a_kernel());

    let linker = InliningLinker::new();
    let inlined_root = linker
        .link(&mut composed_arena, composed_root, StaticLinkScope::All)
        .expect("InliningLinker expands loaded WireIr");
    assert!(!composed_arena.at(inlined_root).names_a_kernel());
    let inlined_kernel = Kernel::from_parts(composed_arena, inlined_root);

    // Reference composition using the original in-memory kernel.
    let orig_ref = KernelStore::intern(&kernel);
    let mut ref_arena = ExprArena::new();
    let rx = ref_arena.push_var(0);
    let ry = ref_arena.push_var(1);
    let rr = ref_arena.push_ref(orig_ref.clone());
    let rtwo = ref_arena.push_const(2.0);
    let rscaled = ref_arena.push_binary(OpKind::Mul, rr, rtwo);
    let rapplied = ref_arena.push_apply(orig_ref, ry, rx);
    let ref_root = ref_arena.push_binary(OpKind::Add, rscaled, rapplied);
    let ref_inlined = InliningLinker::new()
        .link(&mut ref_arena, ref_root, StaticLinkScope::All)
        .expect("reference inlining");
    let ref_kernel = Kernel::from_parts(ref_arena, ref_inlined);

    let inlined_jit = jit_cache::compile(&inlined_kernel, shape).expect("compile inlined");
    let ref_jit = jit_cache::compile(&ref_kernel, shape).expect("compile reference");
    assert_eq!(inlined_jit.uniforms.len(), ref_jit.uniforms.len());

    let inlined_uniforms: Vec<f32> = inlined_jit
        .uniforms
        .iter()
        .enumerate()
        .map(|(idx, u)| u.default.unwrap_or(0.0) + (idx as f32) * 0.5)
        .collect();
    let ctx_inlined = [inlined_uniforms.as_ptr()];
    let mut out_inlined = vec![0.0f32; width * height];
    let mut out_ref = vec![0.0f32; width * height];
    // SAFETY: uniform blocks match declared uniform counts and buffers match `shape`.
    unsafe {
        inlined_jit
            .kernel
            .call(ctx_inlined.as_ptr(), out_inlined.as_mut_ptr());
        ref_jit
            .kernel
            .call(ctx_inlined.as_ptr(), out_ref.as_mut_ptr());
    }

    for i in 0..(width * height) {
        assert_eq!(
            out_inlined[i].to_bits(),
            out_ref[i].to_bits(),
            "inlined composed kernel mismatch at pixel {i}"
        );
    }
}

fn install_opaque(artifact: &aot::Artifact) -> &'static LinkRegistry {
    let target = host_target();
    let unit = ObjectUnit::opaque(
        artifact.contract().clone(),
        artifact.digest,
        artifact.code_entries(target.arch),
    );
    let dir = TempDir::new("scheduled");
    let obj = dir.path.join("scheduled.o");
    let lib = dir
        .path
        .join(format!("libscheduled.{}", shared_ext(target.format)));
    write_object(&obj, target, &[unit]).unwrap();
    link_shared_object(target, &obj, &lib).unwrap();
    let registry = LinkRegistry::global();
    // SAFETY: this test built the image from the local compiler above.
    unsafe { load_shared_object(&lib, registry) }.unwrap();
    registry
}

#[test]
fn linker_reuses_the_installed_pixel_chunk_across_band_counts_and_tails() {
    let field = Kernel::x().add(&Kernel::y().mul(&Kernel::constant(23.)));
    let artifact = crate::Lattice::new([19, 73])
        .on(aot::Targets)
        .compile(&crate::Pixels(&field))
        .unwrap();
    let registry = install_opaque(&artifact);
    let plan = crate::lattice::manifold::PixelPlan::new(&field);
    let installed = registry
        .lookup_compiled_kernel(&plan.field, LatticeShape::new(artifact.extent))
        .expect("the packed field must resolve without IR");
    for height in [73usize, 32, 41] {
        let program = crate::Lattice::frame(19, height).compile(&crate::Pixels(&field));
        let mut entries = program.resident_entries();
        assert!(core::ptr::eq(entries.next().unwrap(), installed.as_ref()));
        assert!(entries.next().is_none());
        let mut out = vec![f32::NAN; 19 * height];
        crate::Lattice::from_buffer(crate::IndexRange::new(0, 0, 19, height), &mut out)
            .collapse(&program);
        for (i, v) in out.into_iter().enumerate() {
            assert_eq!(v, (i % 19) as f32 + 0.5 + ((i / 19) as f32 + 0.5) * 23.);
        }
    }
    registry
        .unregister(artifact.contract().portable_key)
        .unwrap();
}

#[test]
fn linker_rebinds_a_schedule_over_a_compiled_child() {
    let count = crate::ScheduleParam::new(3);
    let child = Kernel::x().add(&crate::Uniform::new(7.).kernel()).by_ref();
    let kernel = Kernel::over_schedule(crate::Monoid::SUM, count, |i| child.add(i));
    let extent = [16, 2];
    let artifact = crate::Lattice::new(extent)
        .on(aot::Targets)
        .compile(&kernel)
        .unwrap();
    assert_eq!(artifact.contract().signature.uniforms.len(), 2);
    assert!(artifact.wasm.starts_with(b"\0asm"));
    let registry = install_opaque(&artifact);
    let program = crate::Lattice::new(extent).compile(&kernel);
    registry
        .unregister(artifact.contract().portable_key)
        .unwrap();
    let code = program.resident_entries().next().unwrap();
    for n in [0, 3, 5] {
        let bound = program.with_schedule_params(&[(count, n)]);
        assert!(core::ptr::eq(
            code.as_bytes().as_ptr(),
            bound.resident_entries().next().unwrap().as_bytes().as_ptr()
        ));
        let mut out = [0.; 32];
        bound.collapse_rows(crate::PlaneRegion::new(16, 2), &mut out);
        for (index, value) in out.into_iter().enumerate() {
            let expected: u32 = (0..n).map(|i| i + (index % 16) as u32 + 7).sum();
            assert_eq!(value, expected as f32);
        }
    }
}

#[test]
fn version_mismatch_and_opaque_unit_behavior() {
    let extent = [8u32, 4u32];
    let shape = LatticeShape::new(extent);
    let width = extent[0] as usize;
    let height = extent[1] as usize;
    let _pitch = width;

    let target = host_target();
    let format = target.format;
    let arch = target.arch;

    // Distinct kernel so it does not collide in global jit_cache with other tests.
    let kernel = Kernel::x()
        .mul(&Kernel::constant(1.5))
        .sub(&Kernel::y().mul(&Kernel::constant(0.75)))
        .add(&Kernel::constant(4.0));
    let aot_artifact = crate::Lattice::new(extent)
        .on(aot::Targets)
        .compile(&kernel)
        .expect("aot::compile");
    let static_artifact = aot_artifact.to_static_artifact(&kernel);
    let entries = aot_artifact.code_entries(arch);

    let dir = TempDir::new("version_opaque");

    // 1. Legacy ABI version (`v1alpha1`) must be rejected with `LinkerError::VersionMismatch`.
    let bad_version = AbiVersion {
        major: 1,
        stage: AbiStage::Alpha(1),
    };
    let tampered_unit = ObjectUnit::from_static_artifact(
        static_artifact.clone(),
        aot_artifact.digest,
        entries.clone(),
    )
    .with_abi_version(bad_version);
    let bad_obj = dir.path.join("tampered.o");
    let bad_dylib = dir.path.join(format!("libtampered.{}", shared_ext(format)));
    write_object(&bad_obj, target, &[tampered_unit]).expect("write tampered .o");
    link_shared_object(target, &bad_obj, &bad_dylib).expect("link tampered shared object");

    let registry = LinkRegistry::new();
    // SAFETY: `bad_dylib` was just emitted by this test to verify version-mismatch rejection.
    let err = unsafe { load_shared_object(&bad_dylib, &registry) }
        .expect_err("tampered ABI version must be rejected");
    assert_eq!(
        err,
        LinkerError::VersionMismatch {
            expected: ABI_VERSION,
            found_raw: bad_version.to_u32(),
        }
    );

    // A body-free unit resolves and executes. Inlining alone needs IR.
    let opaque_unit = ObjectUnit::opaque(
        static_artifact.contract.clone(),
        aot_artifact.digest,
        entries,
    );
    let opaque_obj = dir.path.join("opaque.o");
    let opaque_dylib = dir.path.join(format!("libopaque.{}", shared_ext(format)));
    write_object(&opaque_obj, target, &[opaque_unit]).expect("write opaque .o");
    link_shared_object(target, &opaque_obj, &opaque_dylib).expect("link opaque shared object");

    // SAFETY: `opaque_dylib` was just emitted and linked by this test from trusted AOT code.
    let loaded =
        unsafe { load_shared_object(&opaque_dylib, &registry) }.expect("load opaque shared object");
    assert_eq!(loaded.len(), 1);
    let unit = &loaded[0].unit;
    assert!(unit.body.is_none());
    assert!(unit.kernel_ref.body().is_none());
    let key = unit.contract.portable_key;

    let resolved = registry.resolve_ref(key).expect("registered import");
    assert_eq!(resolved.import(), Some(key.bits()));
    assert!(resolved.body().is_none());

    let resident = registry
        .lookup_compiled_kernel(&kernel, shape)
        .expect("linked program");
    assert!(
        registry
            .lookup_compiled_kernel(&kernel, LatticeShape::new([9, 4]))
            .is_none()
    );
    let global = LinkRegistry::global();
    // SAFETY: the fixture owns code emitted by this build for this host.
    unsafe { load_shared_object(&opaque_dylib, global) }.expect("install opaque image");
    let grid = crate::Lattice::new(extent);
    let program = grid.compile(&kernel);
    let entry = program
        .resident_entries()
        .next()
        .expect("a linked entry must remain resident");
    assert_eq!(entry.as_bytes(), resident.as_bytes());
    let mut samples = vec![0.; width * height];
    program.collapse_rows(crate::PlaneRegion::new(width, height), &mut samples);
    for (index, value) in samples.iter().enumerate() {
        assert_eq!(
            *value,
            (index % width) as f32 * 1.5 - (index / width) as f32 * 0.75 + 4.
        );
    }
    let mut refs = ExprArena::new();
    let root = refs.push_ref(resolved.clone());
    let imported = grid.compile(&Kernel::from_parts(refs, root));
    assert_eq!(
        imported.resident_entries().next().unwrap().as_bytes(),
        resident.as_bytes()
    );
    let mut actual = vec![0.; samples.len()];
    imported.collapse_rows(crate::PlaneRegion::new(width, height), &mut actual);
    assert_eq!(actual, samples);
    global.unregister(key).expect("remove test image");

    let inliner = InliningLinker::new();
    let mut arena = ExprArena::new();
    let r = arena.push_ref(resolved);
    let wire = crate::codegen::linker::encode_term(arena.term(r));
    let (mut arena, r) = crate::codegen::linker::decode_term(&wire, |pk| registry.resolve_ref(pk))
        .expect("a retained imported symbol survives a wire round trip");
    assert_eq!(
        inliner.link(&mut arena, r, StaticLinkScope::All),
        Err(LinkerError::OpaqueRefCannotInline { key })
    );
}

#[test]
fn cross_format_emit_produces_valid_elf_and_macho_magic_headers() {
    let kernel = make_uniform_kernel();
    let extent = [8u32, 8u32];
    let aot_artifact = crate::Lattice::new(extent)
        .on(aot::Targets)
        .compile(&kernel)
        .expect("aot::compile");
    let static_artifact = aot_artifact.to_static_artifact(&kernel);

    // Emit ELF64 (both x86-64 and AArch64).
    for arch in [ObjectArch::X86_64, ObjectArch::AArch64] {
        let unit = ObjectUnit::from_static_artifact(
            static_artifact.clone(),
            aot_artifact.digest,
            aot_artifact.code_entries(arch),
        );
        let target = ObjectTarget {
            format: ObjectFormat::Elf,
            arch,
        };
        let bytes = emit_object(target, &[unit]).expect("ELF emit succeeds");
        assert!(bytes.len() >= 64);
        assert_eq!(&bytes[0..4], b"\x7fELF", "ELF magic header for {arch:?}");
    }

    // Emit Mach-O 64-bit (both x86-64 and AArch64).
    for arch in [ObjectArch::X86_64, ObjectArch::AArch64] {
        let unit = ObjectUnit::from_static_artifact(
            static_artifact.clone(),
            aot_artifact.digest,
            aot_artifact.code_entries(arch),
        );
        let target = ObjectTarget {
            format: ObjectFormat::MachO,
            arch,
        };
        let bytes = emit_object(target, &[unit]).expect("Mach-O emit succeeds");
        assert!(bytes.len() >= 32);
        let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        assert_eq!(
            magic, 0xfeed_facf,
            "Mach-O 64-bit magic header for {arch:?}"
        );
    }

    // Verify mismatched ISA/arch is rejected cleanly.
    let bad_unit = ObjectUnit::from_static_artifact(
        static_artifact,
        aot_artifact.digest,
        vec![ObjectCodeEntry {
            isa: IsaTag::Neon,
            abi: AbiKind::Collapse,
            extent: ExtentSpec::Fixed(extent),
            code: vec![0xC0, 0x03, 0x5F, 0xD6],
        }],
    );
    assert!(matches!(
        emit_object(
            ObjectTarget {
                format: ObjectFormat::Elf,
                arch: ObjectArch::X86_64,
            },
            &[bad_unit],
        ),
        Err(LinkerError::ObjectEmit(_))
    ));
}

#[test]
fn failed_loads_reject_foreign_tier_bad_digest_and_tampered_key_atomically() {
    let extent = [8u32, 4u32];
    let target = host_target();
    let foreign_isa = [IsaTag::Avx2, IsaTag::Avx512, IsaTag::Neon]
        .into_iter()
        .find(|&t| !target.arch.accepts_isa(t))
        .expect("foreign ISA");

    let kernel = Kernel::x()
        .mul(&Kernel::constant(2.25))
        .add(&Kernel::y().mul(&Kernel::constant(1.75)));
    let aot_artifact = crate::Lattice::new(extent)
        .on(aot::Targets)
        .compile(&kernel)
        .expect("aot::compile");
    let static_artifact = aot_artifact.to_static_artifact(&kernel);
    let key = static_artifact.contract.portable_key;
    let entries = aot_artifact.code_entries(target.arch);

    let dir = TempDir::new("atomic_reject");

    // 1. Bad cache_digest must fail and leave `registry` completely untouched (I2).
    let bad_digest_unit = ObjectUnit::from_static_artifact(
        static_artifact.clone(),
        aot_artifact.digest ^ 0xDEAD_BEEF,
        entries.clone(),
    );
    let bad_digest_obj = dir.path.join("bad_digest.o");
    let bad_digest_lib = dir
        .path
        .join(format!("libbad_digest.{}", shared_ext(target.format)));
    write_object(&bad_digest_obj, target, &[bad_digest_unit]).expect("write bad digest .o");
    link_shared_object(target, &bad_digest_obj, &bad_digest_lib).expect("link bad digest lib");

    let registry = LinkRegistry::new();
    // SAFETY: `bad_digest_lib` was emitted by this test to test digest validation rollback.
    let err = unsafe { load_shared_object(&bad_digest_lib, &registry) }
        .expect_err("wrong cache_digest must be rejected");
    assert!(matches!(err, LinkerError::InvalidNativeImpl(_)), "{err}");
    assert!(
        registry.lookup(key).is_none(),
        "failed load must not leave rejected unit in registry"
    );
    assert!(registry.is_empty());

    // 2. Tampered portable_key disagreeing with WireIr body must be rejected atomically.
    let mut tampered_artifact = static_artifact.clone();
    let fake_key = PortableKey::from_bits(key.bits() ^ 0x00FF_00FF);
    tampered_artifact.contract.portable_key = fake_key;
    let tampered_unit =
        ObjectUnit::from_static_artifact(tampered_artifact, aot_artifact.digest, entries);
    let tampered_obj = dir.path.join("tampered_key.o");
    let tampered_lib = dir
        .path
        .join(format!("libtampered_key.{}", shared_ext(target.format)));
    write_object(&tampered_obj, target, &[tampered_unit]).expect("write tampered_key .o");
    link_shared_object(target, &tampered_obj, &tampered_lib).expect("link tampered_key lib");

    // SAFETY: `tampered_lib` was emitted by this test to verify portable_key validation.
    let err = unsafe { load_shared_object(&tampered_lib, &registry) }
        .expect_err("contract portable_key disagreeing with WireIr must be rejected");
    assert!(matches!(err, LinkerError::InvalidNativeImpl(_)), "{err}");
    assert!(registry.lookup(fake_key).is_none());
    assert!(registry.is_empty());

    // 3. Manifest whose only entry is for a foreign CPU tier must be rejected loudly (I1)
    //    and leave `registry` untouched.
    let meta = encode_metadata(&UnitMetadata {
        contract: static_artifact.contract.clone(),
        export: ExportBinding::anonymous(),
        body: Some(static_artifact.body),
    });
    // SAFETY: Never invoked; `register_manifest` rejects before installation.
    let aligned_dummy: KernelFn =
        unsafe { core::mem::transmute::<usize, KernelFn>(16 * KERNEL_CODE_ALIGN) };
    let foreign_entry = CEntryPoint {
        isa: foreign_isa,
        abi: AbiKind::Collapse,
        extent_kind: 0,
        _reserved: 0,
        extent,
        entry: aligned_dummy,
        code_len: 64,
    };
    let flags = FLAG_HAS_IR_BODY
        | if static_artifact.contract.cost_matrix.is_some() {
            FLAG_HAS_COST_MATRIX
        } else {
            0
        }
        | if !static_artifact.contract.factorization.is_empty() {
            FLAG_HAS_FACTORIZATION
        } else {
            0
        };
    let desc = ExternalKernelDesc {
        magic: ABI_MAGIC,
        abi_version: ABI_VERSION_TAG,
        flags,
        tables: 0,
        uniforms: 0,
        _reserved: 0,
        portable_key: key.bits(),
        cache_digest: aot_artifact.digest,
        name_ptr: core::ptr::null(),
        name_len: 0,
        params_ptr: core::ptr::null(),
        params_len: 0,
        entries_ptr: &raw const foreign_entry,
        entries_len: 1,
        meta_ptr: meta.as_ptr(),
        meta_len: meta.len(),
    };
    let desc_ptrs = [&raw const desc];
    let manifest = CManifest {
        ptr: desc_ptrs.as_ptr(),
        len: 1,
    };
    // SAFETY: `manifest`, `desc`, `foreign_entry`, and `meta` are valid for the duration
    // of this call, which returns `Err` without retaining any pointers.
    let err = unsafe { register_manifest(&manifest, &registry) }
        .expect_err("foreign-tier-only manifest must be rejected");
    assert!(matches!(err, LinkerError::InvalidNativeImpl(_)), "{err}");
    assert!(
        registry.lookup(key).is_none(),
        "rejected foreign-tier manifest must leave registry empty"
    );
}

#[test]
fn object_and_dylib_round_trip_preserves_factorization_and_rejects_flag_mismatch() {
    use crate::codegen::linker::{CutOpCount, FieldSort};
    use crate::ir::Variance;

    let target = host_target();
    let extent = [16u32, 4u32];
    let kernel = Kernel::x().sin().add(&Kernel::y().cos());
    let aot_artifact = crate::Lattice::new(extent)
        .on(aot::Targets)
        .compile(&kernel)
        .expect("aot::compile factored kernel");
    let static_artifact = aot_artifact.to_static_artifact(&kernel);
    assert_eq!(static_artifact.contract.factorization.cuts.len(), 2);
    assert_eq!(
        static_artifact
            .contract
            .factorization
            .cut(Variance::X)
            .expect("X cut")
            .wire_fields,
        vec![FieldSort::Real]
    );
    assert_eq!(
        static_artifact
            .contract
            .factorization
            .cut(Variance::X)
            .expect("X cut")
            .ops,
        vec![CutOpCount {
            op: OpKind::Sin,
            count: 1,
        }]
    );

    let unit_spec = ObjectUnit::from_static_artifact(
        static_artifact.clone(),
        aot_artifact.digest,
        aot_artifact.code_entries(target.arch),
    );
    let dir = TempDir::new("factorization_roundtrip");
    let obj_path = dir.path.join("factored.o");
    let dylib_path = dir
        .path
        .join(format!("libfactored.{}", shared_ext(target.format)));
    write_object(&obj_path, target, &[unit_spec]).expect("write factored .o");
    link_shared_object(target, &obj_path, &dylib_path).expect("link factored shared object");

    let registry = LinkRegistry::new();
    // SAFETY: `dylib_path` was just emitted and linked by this test from trusted AOT code.
    let loaded =
        unsafe { load_shared_object(&dylib_path, &registry) }.expect("dlopen factored dylib");
    assert_eq!(loaded.len(), 1);
    assert_eq!(
        loaded[0].unit.contract.factorization, static_artifact.contract.factorization,
        "Factorization must round-trip identically across .o -> .dylib/.so -> dlopen"
    );

    // A manifest whose ExternalKernelDesc clears FLAG_HAS_FACTORIZATION while
    // `.pixelflow` carries a non-empty Factorization must be rejected cleanly.
    let meta = encode_metadata(&UnitMetadata {
        contract: static_artifact.contract.clone(),
        export: ExportBinding::anonymous(),
        body: Some(static_artifact.body),
    });
    let desc = ExternalKernelDesc {
        magic: ABI_MAGIC,
        abi_version: ABI_VERSION_TAG,
        flags: FLAG_HAS_IR_BODY | FLAG_HAS_COST_MATRIX, // deliberately missing FLAG_HAS_FACTORIZATION
        tables: 0,
        uniforms: 0,
        _reserved: 0,
        portable_key: static_artifact.contract.portable_key.bits(),
        cache_digest: aot_artifact.digest,
        name_ptr: core::ptr::null(),
        name_len: 0,
        params_ptr: core::ptr::null(),
        params_len: 0,
        entries_ptr: core::ptr::null(),
        entries_len: 0,
        meta_ptr: meta.as_ptr(),
        meta_len: meta.len(),
    };
    let desc_ptrs = [&raw const desc];
    let manifest = CManifest {
        ptr: desc_ptrs.as_ptr(),
        len: 1,
    };
    let reg2 = LinkRegistry::new();
    // SAFETY: `manifest`, `desc`, and `meta` are valid for the duration of this call.
    let err = unsafe { register_manifest(&manifest, &reg2) }
        .expect_err("missing FLAG_HAS_FACTORIZATION must be rejected");
    assert!(matches!(err, LinkerError::InvalidNativeImpl(_)), "{err}");
}
