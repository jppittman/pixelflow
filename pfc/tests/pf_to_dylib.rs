//! End-to-end integration tests for the `pfc` standalone `.pf` AOT compiler CLI.
//!
//! Exercises:
//! 1. `.pf` -> `pfc --emit shared` -> `.dylib`/`.so` -> `load_shared_object`:
//!    - Dynamic execution of the loaded `KernelFn` vs JIT (bit-exact `f32` parity).
//!    - Static inlining of the embedded `WireIr` via `InliningLinker` vs direct
//!      reference composition (bit-exact `f32` parity).
//! 2. Cross-format `.o` emission (`--emit obj --format elf --arch x86_64`)
//!    producing a valid `\x7fELF` relocatable object.
//! 3. Opaque shared object emission (`--emit shared --no-ir`): native code runs
//!    bit-exact while `LinkRegistry::resolve_ref` and `InliningLinker` return
//!    `LinkerError::OpaqueRefCannotInline`.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use pixelflow_codegen::isa;
use pixelflow_codegen::jit_cache;
use pixelflow_codegen::linker::{
    AbiKind, DynamicLinker, ExtentSpec, ImplTarget, InliningLinker, IsaTag, KERNEL_CODE_ALIGN,
    LinkRegistry, LinkerError, ObjectArch, ObjectFormat, StaticLinkScope, StaticLinker,
    UniformSort, compiled_kernel_from_impl, load_shared_object,
};
use pixelflow_frontend::{compile_pf_source, macro_tier};
use pixelflow_ir::arena::ExprArena;
use pixelflow_ir::kind::OpKind;
use pixelflow_ir::{Kernel, KernelStore, LatticeShape};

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
        let path = std::env::temp_dir().join(format!("pfc_e2e_{label}_{pid}_{id}"));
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

const RING_PF: &str = r#"
pub fn ring(cx: f32, cy: f32, r: f32) -> f32 {
    let dx = X - cx;
    let dy = Y - cy;
    ((dx * dx + dy * dy).sqrt() - r).abs()
}
"#;

const DISC_PF: &str = r#"
pub fn disc(cx: f32, cy: f32, r: f32) -> f32 {
    let dx = X - cx;
    let dy = Y - cy;
    (dx * dx + dy * dy).sqrt() - r
}
"#;

#[test]
fn pf_to_dylib_dynamic_and_static_inlining_bit_exact() {
    let extent = [16u32, 8u32];
    let shape = LatticeShape::new(extent);
    let width = extent[0] as usize;
    let height = extent[1] as usize;
    let pitch = width;

    let format = ObjectFormat::host();
    let host_isa = IsaTag::from(isa::detect());

    let dir = TempDir::new("ring_dylib");
    let pf_path = dir.path.join("ring.pf");
    let dylib_path = dir.path.join(format!("libring.{}", shared_ext(format)));
    std::fs::write(&pf_path, RING_PF).expect("write ring.pf");

    let output = Command::new(env!("CARGO_BIN_EXE_pfc"))
        .arg(&pf_path)
        .arg("--emit")
        .arg("shared")
        .arg("--extent")
        .arg("16x8")
        .arg("-o")
        .arg(&dylib_path)
        .output()
        .expect("invoke pfc");
    assert!(
        output.status.success(),
        "pfc failed: stdout={}, stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    // Compile the same `.pf` source in-process to obtain the reference Kernel.
    let module = compile_pf_source(RING_PF, macro_tier()).expect("compile_pf_source");
    let entry = module.entry("ring").expect("ring entry");
    let kernel = entry.kernel().expect("scalar f32 kernel");

    let registry = LinkRegistry::new();
    // SAFETY: `dylib_path` was just compiled by `pfc` from trusted `.pf` source in this test.
    let loaded = unsafe { load_shared_object(&dylib_path, &registry) }.expect("load_shared_object");
    assert_eq!(loaded.len(), 1);
    let unit = &loaded[0];
    assert!(unit.body.is_some());
    assert!(unit.kernel_ref.is_some());

    // 1. Dynamic link: execute loaded KernelFn directly vs JIT baseline — bit-exact.
    let native = registry
        .select_impl(
            unit.contract.portable_key,
            ImplTarget {
                isa: host_isa,
                abi: AbiKind::Collapse,
                extent: ExtentSpec::Fixed(extent),
            },
        )
        .expect("host ISA native impl present");
    assert_eq!(
        (native.entry as usize) % KERNEL_CODE_ALIGN,
        0,
        "loaded KernelFn must be 4 KiB aligned"
    );

    let uniforms = [5.25f32, 3.5f32, 4.0f32];
    let origin = [-2.0f32, 1.0f32];
    let ctx = [uniforms.as_ptr(), origin.as_ptr()];

    let mut out_direct = vec![0.0f32; width * height];
    // SAFETY: `native.entry` is a validated `Collapse` kernel for `[16, 8]` with 0 tables.
    unsafe {
        (native.entry)(ctx.as_ptr(), out_direct.as_mut_ptr(), pitch);
    }

    let baseline_shape = LatticeShape::new([extent[0], extent[1] + 1]);
    let jit_baseline = jit_cache::compile(kernel, baseline_shape).expect("jit_cache::compile");
    assert_ne!(
        jit_baseline.kernel.as_bytes().as_ptr(),
        native.entry as *const u8,
        "baseline must be JIT-compiled, not the linked image"
    );
    let mut out_jit = vec![0.0f32; width * (height + 1)];
    // SAFETY: `ctx` and `out_jit` satisfy `CompiledKernel::call` bounds.
    unsafe {
        jit_baseline
            .kernel
            .call(ctx.as_ptr(), out_jit.as_mut_ptr(), pitch);
    }

    for i in 0..(width * height) {
        assert_eq!(
            out_direct[i].to_bits(),
            out_jit[i].to_bits(),
            "dynamic KernelFn mismatch at pixel {i}: {} vs {}",
            out_direct[i],
            out_jit[i]
        );
    }

    // 2. Static link (inlining): compose decoded WireIr (`KernelRef`) into a
    // larger kernel, inline with `InliningLinker`, and assert bit-exact parity.
    let loaded_ref = unit.kernel_ref.clone().expect("decoded KernelRef present");
    let mut composed_arena = ExprArena::new();
    let x = composed_arena.push_var(0);
    let y = composed_arena.push_var(1);
    let r = composed_arena.push_ref(loaded_ref.clone());
    let half = composed_arena.push_const(0.5);
    let scaled = composed_arena.push_binary(OpKind::Mul, r, half);
    let swapped = composed_arena.push_apply(loaded_ref, y, x);
    let composed_root = composed_arena.push_binary(OpKind::Add, scaled, swapped);
    assert!(composed_arena.names_a_kernel());

    let linker = InliningLinker::for_registry(&registry);
    let inlined_root = linker
        .link(&mut composed_arena, composed_root, StaticLinkScope::All)
        .expect("InliningLinker expands loaded WireIr");
    assert!(!composed_arena.at(inlined_root).names_a_kernel());
    let inlined_kernel = Kernel::from_parts(composed_arena, inlined_root);

    let orig_ref = KernelStore::intern(kernel);
    let mut ref_arena = ExprArena::new();
    let rx = ref_arena.push_var(0);
    let ry = ref_arena.push_var(1);
    let rr = ref_arena.push_ref(orig_ref.clone());
    let rhalf = ref_arena.push_const(0.5);
    let rscaled = ref_arena.push_binary(OpKind::Mul, rr, rhalf);
    let rswapped = ref_arena.push_apply(orig_ref, ry, rx);
    let ref_root = ref_arena.push_binary(OpKind::Add, rscaled, rswapped);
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
        .map(|(idx, u)| u.default.unwrap_or(0.0) + (idx as f32) * 1.25 + 2.0)
        .collect();
    let ctx_inlined = [inlined_uniforms.as_ptr(), origin.as_ptr()];
    let mut out_inlined = vec![0.0f32; width * height];
    let mut out_ref = vec![0.0f32; width * height];
    // SAFETY: uniform blocks match declared uniform counts and buffers match `shape`.
    unsafe {
        inlined_jit
            .kernel
            .call(ctx_inlined.as_ptr(), out_inlined.as_mut_ptr(), pitch);
        ref_jit
            .kernel
            .call(ctx_inlined.as_ptr(), out_ref.as_mut_ptr(), pitch);
    }

    for i in 0..(width * height) {
        assert_eq!(
            out_inlined[i].to_bits(),
            out_ref[i].to_bits(),
            "inlined composed kernel mismatch at pixel {i}"
        );
    }
}

#[test]
fn emit_obj_elf_x86_64_produces_valid_elf_header() {
    let dir = TempDir::new("elf_x86_64");
    let pf_path = dir.path.join("ring.pf");
    let obj_path = dir.path.join("ring.o");
    std::fs::write(&pf_path, RING_PF).expect("write ring.pf");

    let output = Command::new(env!("CARGO_BIN_EXE_pfc"))
        .arg(&pf_path)
        .arg("--emit")
        .arg("obj")
        .arg("--format")
        .arg("elf")
        .arg("--arch")
        .arg("x86_64")
        .arg("--extent")
        .arg("16x8")
        .arg("-o")
        .arg(&obj_path)
        .output()
        .expect("invoke pfc");
    assert!(
        output.status.success(),
        "pfc --emit obj --format elf --arch x86_64 failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let bytes = std::fs::read(&obj_path).expect("read ring.o");
    assert!(bytes.len() >= 64, "ELF object unexpectedly small");
    assert_eq!(&bytes[0..4], b"\x7fELF", "expected ELF64 magic header");
}

#[test]
fn no_ir_produces_opaque_shared_object_that_runs_bit_exact_and_refuses_inlining() {
    let extent = [16u32, 8u32];
    let shape = LatticeShape::new(extent);
    let width = extent[0] as usize;
    let height = extent[1] as usize;
    let pitch = width;

    let format = ObjectFormat::host();
    let host_isa = IsaTag::from(isa::detect());

    let dir = TempDir::new("opaque_disc");
    let pf_path = dir.path.join("disc.pf");
    let dylib_path = dir.path.join(format!("libdisc.{}", shared_ext(format)));
    std::fs::write(&pf_path, DISC_PF).expect("write disc.pf");

    let output = Command::new(env!("CARGO_BIN_EXE_pfc"))
        .arg(&pf_path)
        .arg("--emit")
        .arg("shared")
        .arg("--no-ir")
        .arg("--extent")
        .arg("16x8")
        .arg("-o")
        .arg(&dylib_path)
        .output()
        .expect("invoke pfc --no-ir");
    assert!(
        output.status.success(),
        "pfc --no-ir failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let module = compile_pf_source(DISC_PF, macro_tier()).expect("compile_pf_source");
    let kernel = module
        .entry("disc")
        .expect("disc entry")
        .kernel()
        .expect("f32 kernel");

    let registry = LinkRegistry::new();
    // SAFETY: `dylib_path` was just compiled by `pfc --no-ir` from trusted `.pf` source in this test.
    let loaded =
        unsafe { load_shared_object(&dylib_path, &registry) }.expect("load opaque shared object");
    assert_eq!(loaded.len(), 1);
    let unit = &loaded[0];
    assert!(unit.body.is_none());
    assert!(unit.kernel_ref.is_none());
    let key = unit.contract.portable_key;

    assert_eq!(
        registry.resolve_ref(key),
        Err(LinkerError::OpaqueRefCannotInline { key })
    );

    let stub_ref = KernelStore::intern(kernel);
    let mut opaque_map = BTreeMap::new();
    opaque_map.insert(stub_ref.key(), key);
    let inliner = InliningLinker::refusing_opaque(opaque_map);
    let mut arena = ExprArena::new();
    let r = arena.push_ref(stub_ref);
    assert_eq!(
        inliner.link(&mut arena, r, StaticLinkScope::All),
        Err(LinkerError::OpaqueRefCannotInline { key })
    );

    let native = registry
        .select_impl(
            key,
            ImplTarget {
                isa: host_isa,
                abi: AbiKind::Collapse,
                extent: ExtentSpec::Fixed(extent),
            },
        )
        .expect("opaque unit has host ISA native impl");
    // SAFETY: `native` came from `load_shared_object` (`RTLD_NODELETE`, process-lifetime).
    let compiled = unsafe { compiled_kernel_from_impl(native, 0) }.expect("wrap native impl");
    let jit = jit_cache::compile(kernel, shape).expect("JIT baseline");

    let uniforms = [6.0f32, 3.25f32, 2.75f32];
    let origin = [-1.5f32, 0.5f32];
    let ctx = [uniforms.as_ptr(), origin.as_ptr()];
    let mut out_opaque = vec![0.0f32; width * height];
    let mut out_jit = vec![0.0f32; width * height];
    // SAFETY: both kernels are compiled for `[16, 8]` with 0 tables.
    unsafe {
        compiled.call(ctx.as_ptr(), out_opaque.as_mut_ptr(), pitch);
        jit.kernel.call(ctx.as_ptr(), out_jit.as_mut_ptr(), pitch);
    }

    for i in 0..(width * height) {
        assert_eq!(
            out_opaque[i].to_bits(),
            out_jit[i].to_bits(),
            "opaque native execution mismatch at pixel {i}"
        );
    }
}

/// First-use order (`b` before `a`) differs from declaration order (`unused, a, b`),
/// and `unused` is dropped by compilation.
const REORDERED_PF: &str = r#"
pub fn linear(unused: f32, a: f32, b: f32) -> f32 {
    X * b - a
}
"#;

#[test]
fn pfc_exposes_parameter_slot_bindings_for_reordered_and_dropped_params() {
    let extent = [16u32, 4u32];
    let width = extent[0] as usize;
    let height = extent[1] as usize;
    let pitch = width;

    let format = ObjectFormat::host();
    let host_isa = IsaTag::from(isa::detect());

    let dir = TempDir::new("reordered_params");
    let pf_path = dir.path.join("linear.pf");
    let dylib_path = dir.path.join(format!("liblinear.{}", shared_ext(format)));
    std::fs::write(&pf_path, REORDERED_PF).expect("write linear.pf");

    let output = Command::new(env!("CARGO_BIN_EXE_pfc"))
        .arg(&pf_path)
        .arg("--emit")
        .arg("shared")
        .arg("--extent")
        .arg("16x4")
        .arg("-o")
        .arg(&dylib_path)
        .output()
        .expect("invoke pfc");
    assert!(
        output.status.success(),
        "pfc failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let registry = LinkRegistry::new();
    // SAFETY: `dylib_path` was just compiled by `pfc` from trusted `.pf` source in this test.
    let loaded = unsafe { load_shared_object(&dylib_path, &registry) }.expect("load shared object");
    assert_eq!(loaded.len(), 1);
    let unit = &loaded[0];

    // Verify entry name and declaration-order parameter bindings (B1).
    assert_eq!(unit.contract.entry_name.as_deref(), Some("linear"));
    assert_eq!(unit.contract.parameters.len(), 3);
    assert_eq!(unit.contract.parameters[0].name, "unused");
    assert_eq!(unit.contract.parameters[0].sort, UniformSort::Real);
    assert_eq!(unit.contract.parameters[0].slot, None);
    assert_eq!(unit.contract.parameters[1].name, "a");
    assert_eq!(unit.contract.parameters[2].name, "b");

    // `b` is used first so it lands in slot 0; `a` lands in slot 1; `unused` is dropped.
    let slot_a = unit
        .contract
        .param_slot("a")
        .expect("a declared")
        .expect("a active") as usize;
    let slot_b = unit
        .contract
        .param_slot("b")
        .expect("b declared")
        .expect("b active") as usize;
    assert_eq!(unit.contract.param_slot("unused"), Some(None));
    assert_eq!(
        slot_b, 0,
        "first-used parameter `b` lands in runtime slot 0"
    );
    assert_eq!(
        slot_a, 1,
        "second-used parameter `a` lands in runtime slot 1"
    );
    assert_eq!(unit.contract.signature.uniforms.len(), 2);

    // Bind `(a = 100.0, b = 1.0)` using the contract's slot map and verify `X * 1 - 100`.
    let mut uniforms = vec![0.0f32; unit.contract.signature.uniforms.len()];
    uniforms[slot_a] = 100.0;
    uniforms[slot_b] = 1.0;

    let native = registry
        .select_impl(
            unit.contract.portable_key,
            ImplTarget {
                isa: host_isa,
                abi: AbiKind::Collapse,
                extent: ExtentSpec::Fixed(extent),
            },
        )
        .expect("host ISA native impl present");

    let origin = [0.0f32, 0.0f32];
    let ctx = [uniforms.as_ptr(), origin.as_ptr()];
    let mut out = vec![0.0f32; width * height];
    // SAFETY: `native.entry` is a validated `Collapse` kernel for `[16, 4]` with 0 tables.
    unsafe {
        (native.entry)(ctx.as_ptr(), out.as_mut_ptr(), pitch);
    }

    for y in 0..height {
        for x in 0..width {
            let expected = (x as f32) * 1.0 - 100.0;
            let got = out[y * pitch + x];
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "mismatch at ({x}, {y}): got {got}, expected {expected}"
            );
        }
    }
}

#[test]
fn emit_shared_links_requested_arch_or_refuses_loudly() {
    let dir = TempDir::new("shared_arch_check");
    let pf_path = dir.path.join("ring.pf");
    std::fs::write(&pf_path, RING_PF).expect("write ring.pf");

    // 1. Cross-format `--emit shared` must always fail loudly and never emit a bogus library.
    let foreign_format = match ObjectFormat::host() {
        ObjectFormat::MachO => "elf",
        ObjectFormat::Elf => "macho",
    };
    let bad_out = dir.path.join("libforeign.out");
    let output = Command::new(env!("CARGO_BIN_EXE_pfc"))
        .arg(&pf_path)
        .arg("--emit")
        .arg("shared")
        .arg("--format")
        .arg(foreign_format)
        .arg("--extent")
        .arg("8x8")
        .arg("-o")
        .arg(&bad_out)
        .output()
        .expect("invoke pfc");
    assert!(
        !output.status.success(),
        "cross-format --emit shared must fail loudly"
    );
    assert!(
        !bad_out.exists(),
        "failed --emit shared must not leave an output file behind"
    );

    // 2. Cross-architecture `--emit shared` on host format:
    //    - On Mach-O (macOS), Apple `cc -dynamiclib -arch <arch>` links a real library of the
    //      requested architecture (never an empty host-arch dylib).
    //    - On ELF (Linux), host `cc` cannot link a foreign arch and must fail loudly.
    let other_arch = match ObjectArch::host() {
        ObjectArch::AArch64 => "x86_64",
        ObjectArch::X86_64 => "aarch64",
    };
    let cross_out = dir
        .path
        .join(format!("libcross.{}", shared_ext(ObjectFormat::host())));
    let output = Command::new(env!("CARGO_BIN_EXE_pfc"))
        .arg(&pf_path)
        .arg("--emit")
        .arg("shared")
        .arg("--arch")
        .arg(other_arch)
        .arg("--extent")
        .arg("8x8")
        .arg("-o")
        .arg(&cross_out)
        .output()
        .expect("invoke pfc cross-arch shared");

    match ObjectFormat::host() {
        ObjectFormat::MachO => {
            assert!(
                output.status.success(),
                "macOS --emit shared --arch {other_arch} failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let bytes = std::fs::read(&cross_out).expect("read cross-arch Mach-O dylib");
            assert!(bytes.len() >= 32);
            let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
            let cputype = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
            assert_eq!(magic, 0xfeed_facf, "expected 64-bit Mach-O magic");
            let expected_cputype = match other_arch {
                "x86_64" => 0x0100_0007u32,  // CPU_TYPE_X86_64
                "aarch64" => 0x0100_000Cu32, // CPU_TYPE_ARM64
                _ => unreachable!(),
            };
            assert_eq!(
                cputype, expected_cputype,
                "linked Mach-O dylib must match requested --arch {other_arch}"
            );
        }
        ObjectFormat::Elf => {
            assert!(
                !output.status.success(),
                "cross-arch ELF --emit shared must fail loudly on host cc"
            );
            assert!(!cross_out.exists());
        }
    }
}
