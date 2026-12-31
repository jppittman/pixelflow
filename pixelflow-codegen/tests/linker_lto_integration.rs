#![cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
//! End-to-end LTO integration tests verifying:
//! 1. `v1alpha4` `Contract::cost_matrix` round-trips losslessly with
//!    `pixelflow_ir::operations::OperationMatrix` (including fold trip counts)
//!    across `.o` -> `.dylib`/`.so` -> `dlopen`.
//! 2. `LinkRegistry` implements `pixelflow_search`'s `LinkOracle` seam so:
//!    - `CostModel::with_oracle(&registry)` prices `ENode::Ref` from the ABI's
//!      `CostMatrix` + `call_overhead` (not `0`, and without walking body IR).
//!    - An opaque (`body: None`) `.dylib`/`.so` unit refuses inlining cleanly in
//!      the e-graph (preserving the `Ref` intact) and returns
//!      `OptimizationError::OpaqueRef` cleanly under `Dwrt` instead of panicking.
//!    - An IR-carrying (`body: Some(_)`) `.dylib`/`.so` unit allows inline-vs-call
//!      choice in the e-graph driven directly by the ABI's `CostMatrix` +
//!      `call_overhead`.
//! 3. `LinkRegistry::global()` and the `linker::*` global facade functions
//!    converge cleanly onto one process-global registry.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use pixelflow_codegen::aot;
use pixelflow_codegen::jit_cache;
use pixelflow_codegen::linker::{
    self, CostMatrix, DynamicLinker, ExtentSpec, ImplTarget, LinkRegistry, LinkerError,
    ObjectFormat, ObjectTarget, ObjectUnit, compiled_kernel_from_impl, link_shared_object,
    load_shared_object, write_object,
};
use pixelflow_ir::operations::OperationMatrix;
use pixelflow_ir::{ExprArena, Kernel, KernelKey, KernelStore, LatticeShape, OpKind, Variance};
use pixelflow_search::egraph::decision::SearchModel;
use pixelflow_search::egraph::{CostModel, DEFAULT_UNKNOWN_TRIPS};
use pixelflow_search::runtime::tiles::ApplicationSearch;
use pixelflow_search::runtime::tiles::invocation::{LinkOracle, Protocol, RefContract, Weights};
use pixelflow_search::runtime::{OptimizationError, RowSearch};

fn collapse_protocol() -> Protocol {
    use pixelflow_search::runtime::tiles::invocation::Inputs;
    Protocol {
        fixed: Inputs {
            body: 0,
            branches: 2,
            moves: 3,
            stack: 2,
            loads: 1,
            stores: 2,
            calls: 1,
        },
        coordinate_loads: 1,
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
        let path = std::env::temp_dir().join(format!("pixelflow_lto_test_{label}_{pid}_{id}"));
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

#[test]
fn dylib_cost_matrix_round_trips_identically_with_operation_matrix_including_folds() {
    let extent = [16u32, 4u32];
    let target = ObjectTarget::host();

    // Kernel with a 10-trip fold plus an outer Y-only op so both fold trip
    // counts and distinct spatial rows (`Y` vs `COORDS`) are exercised.
    let folded = Kernel::sum_over(10, |i| Kernel::x().mul(i).sin().add(&Kernel::y().cos()))
        .add(&Kernel::y().abs());

    let expected_matrix: OperationMatrix = folded
        .operations()
        .matrix(|h| h.known_range().map_or(DEFAULT_UNKNOWN_TRIPS, |r| r.len()));
    assert_eq!(expected_matrix.row(Variance::COORDS)[OpKind::Sin], 10);
    assert_eq!(expected_matrix.row(Variance::COORDS)[OpKind::Mul], 10);
    // 10 body adds + 9 fold-combiner adds + 1 outer add = 20.
    assert_eq!(expected_matrix.row(Variance::COORDS)[OpKind::Add], 20);
    // `cos(y)` is invariant in the fold binder `i`, so OperationSummary hoists it to `Y` once.
    assert_eq!(expected_matrix.row(Variance::Y)[OpKind::Cos], 1);
    assert_eq!(expected_matrix.row(Variance::Y)[OpKind::Abs], 1);

    let aot_artifact = aot::compile(&folded, extent).expect("aot::compile folded kernel");
    let mut static_artifact = aot_artifact.to_static_artifact(&folded);
    // Stamp an explicit non-zero call_overhead into the ABI CostMatrix.
    static_artifact.contract.cost_matrix =
        Some(CostMatrix::from_operation_matrix(&expected_matrix, 27));

    let unit_spec = ObjectUnit::from_static_artifact(
        static_artifact.clone(),
        aot_artifact.digest,
        aot_artifact.code_entries(target.arch),
    );

    let dir = TempDir::new("cost_matrix_fold");
    let obj_path = dir.path.join("folded.o");
    let dylib_path = dir
        .path
        .join(format!("libfolded.{}", shared_ext(target.format)));
    write_object(&obj_path, target, &[unit_spec]).expect("write .o");
    link_shared_object(target, &obj_path, &dylib_path).expect("link shared object");

    let registry = LinkRegistry::new();
    // SAFETY: `dylib_path` was just emitted and linked by this test from trusted AOT code.
    let loaded =
        unsafe { load_shared_object(&dylib_path, &registry) }.expect("dlopen shared object");
    assert_eq!(loaded.len(), 1);
    let unit = &loaded[0].unit;
    let decoded_cm = unit
        .contract
        .cost_matrix
        .as_ref()
        .expect("decoded Contract must retain CostMatrix");
    assert_eq!(decoded_cm.call_overhead, 27);
    assert_eq!(
        decoded_cm.to_operation_matrix(),
        expected_matrix,
        "v1alpha4 CostMatrix must round-trip losslessly with OperationMatrix including fold trips"
    );

    let kref = unit
        .kernel_ref
        .as_ref()
        .expect("body-backed unit has KernelRef");
    let oracle_contract = registry
        .contract(kref.key())
        .expect("LinkOracle projects loaded unit contract");
    assert!(oracle_contract.inlineable);
    assert_eq!(oracle_contract.operations, expected_matrix);
    assert_eq!(oracle_contract.call_overhead, 27);
    assert_eq!(oracle_contract.variance, Variance::COORDS);
    assert_eq!(oracle_contract.cofactors, [Variance::X, Variance::Y]);
    assert!(
        registry.protocol(kref.key()).is_some(),
        "loaded host-ISA native unit must expose a call Protocol"
    );
}

#[test]
fn opaque_dylib_prices_via_cost_matrix_refuses_inlining_and_rejects_dwrt() {
    let extent = [16u32, 4u32];
    let shape = LatticeShape::new(extent);
    let target = ObjectTarget::host();

    let heavy = Kernel::sum_over(8, |i| Kernel::x().mul(i).sin());
    let expected_matrix = heavy
        .operations()
        .matrix(|h| h.known_range().map_or(DEFAULT_UNKNOWN_TRIPS, |r| r.len()));

    let aot_artifact = aot::compile(&heavy, extent).expect("aot::compile heavy kernel");
    let mut static_artifact = aot_artifact.to_static_artifact(&heavy);
    let call_overhead = 33u32;
    static_artifact.contract.cost_matrix = Some(CostMatrix::from_operation_matrix(
        &expected_matrix,
        call_overhead,
    ));

    // Emit as an OPAQUE unit (`body: None`).
    let opaque_spec = ObjectUnit::opaque(
        static_artifact.contract.clone(),
        aot_artifact.digest,
        aot_artifact.code_entries(target.arch),
    );
    let dir = TempDir::new("opaque_lto");
    let obj_path = dir.path.join("opaque.o");
    let dylib_path = dir
        .path
        .join(format!("libopaque.{}", shared_ext(target.format)));
    write_object(&obj_path, target, &[opaque_spec]).expect("write opaque .o");
    link_shared_object(target, &obj_path, &dylib_path).expect("link opaque shared object");

    let registry = LinkRegistry::new();
    // SAFETY: `dylib_path` was just emitted and linked by this test from trusted AOT code.
    let loaded =
        unsafe { load_shared_object(&dylib_path, &registry) }.expect("dlopen opaque shared object");
    assert_eq!(loaded.len(), 1);
    assert!(loaded[0].unit.body.is_none());
    assert!(loaded[0].unit.kernel_ref.is_none());
    let key = loaded[0].unit.contract.portable_key;
    assert_eq!(
        registry.resolve_ref(key),
        Err(LinkerError::OpaqueRefCannotInline { key })
    );

    // Executing the loaded opaque native code directly matches JIT bit-for-bit.
    let native = registry
        .select_impl(
            key,
            ImplTarget::host(linker::AbiKind::Collapse, ExtentSpec::Fixed(extent)),
        )
        .expect("opaque unit carries host-ISA native impl");
    // SAFETY: `native` came from `load_shared_object` (`RTLD_NODELETE`).
    let compiled = unsafe { compiled_kernel_from_impl(native, 0) }.expect("wrap opaque impl");
    let jit = jit_cache::compile(&heavy, shape).expect("JIT baseline");
    let (dummy_u, origin) = (0.0f32, [0.5f32, 0.5f32]);
    let ctx = [&raw const dummy_u, origin.as_ptr()];
    let mut out_native = vec![0.0f32; (extent[0] * extent[1]) as usize];
    let mut out_jit = vec![0.0f32; (extent[0] * extent[1]) as usize];
    // SAFETY: both kernels are compiled for `extent` with 0 tables.
    unsafe {
        compiled.call(ctx.as_ptr(), out_native.as_mut_ptr(), extent[0] as usize);
        jit.kernel
            .call(ctx.as_ptr(), out_jit.as_mut_ptr(), extent[0] as usize);
    }
    assert_eq!(
        out_native.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        out_jit.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "opaque dylib native execution must match JIT bit-for-bit"
    );

    // Feed the loaded ABI `Contract` into a test-local `LinkOracle` keyed by a
    // zero-`Sin` stub `KernelRef` (without polluting `LinkRegistry`) to verify
    // `pixelflow-search`'s opaque gating and `CostMatrix` pricing directly.
    struct TestOpaqueOracle {
        key: KernelKey,
        contract: RefContract,
        protocol: Protocol,
    }
    impl LinkOracle for TestOpaqueOracle {
        fn contract(&self, key: KernelKey) -> Option<RefContract> {
            (key == self.key).then(|| self.contract.clone())
        }
        fn protocol(&self, key: KernelKey) -> Option<Protocol> {
            (key == self.key).then_some(self.protocol)
        }
    }

    let cm = loaded[0]
        .unit
        .contract
        .cost_matrix
        .as_ref()
        .expect("opaque unit carries CostMatrix");
    let opaque_ref = KernelStore::intern(&Kernel::x());
    let opaque_key = opaque_ref.key();
    let oracle_contract = RefContract {
        variance: loaded[0].unit.contract.dependencies.variance,
        cofactors: loaded[0].unit.contract.dependencies.cofactors,
        operations: cm.to_operation_matrix(),
        call_overhead: cm.call_overhead,
        inlineable: false,
    };
    assert_eq!(oracle_contract.operations, expected_matrix);
    assert_eq!(oracle_contract.call_overhead, call_overhead);
    let oracle = TestOpaqueOracle {
        key: opaque_key,
        contract: oracle_contract.clone(),
        protocol: collapse_protocol(),
    };

    // 1. `CostModel::with_oracle(&oracle)` prices `ENode::Ref` from the ABI
    // CostMatrix + call_overhead, NOT `0` (and NOT the stub body).
    let model = CostModel::latency_prior();
    assert_eq!(
        model.ref_cost(opaque_key, None),
        0,
        "bare CostModel without LinkOracle prices ENode::Ref at 0"
    );

    let expected_unit_cost = oracle_contract.unit_price(&model);
    assert!(expected_unit_cost > 8 * model.cost(OpKind::Sin) as u64);
    assert_eq!(
        model.with_oracle(&oracle).ref_cost(opaque_key),
        expected_unit_cost,
        "CostModel::with_oracle must price ENode::Ref from ABI CostMatrix + call_overhead"
    );

    // 2. In `ApplicationSearch`, an opaque unit refuses inlining cleanly
    // even if the search model makes calls prohibitively expensive.
    let mut caller_arena = ExprArena::new();
    let r = caller_arena.push_ref(opaque_ref.clone());
    let two = caller_arena.push_const(2.0);
    let scaled = caller_arena.push_binary(OpKind::Mul, r, two);
    let y = caller_arena.push_var(1);
    let root = caller_arena.push_binary(OpKind::Add, scaled, y);

    let mut expensive_calls = SearchModel::default();
    expensive_calls.boundary.invoke = Weights {
        calls: 100_000,
        ..Weights::baseline()
    };
    let plans = ApplicationSearch::new(&caller_arena, root, extent)
        .model(&expensive_calls)
        .with_oracle(&oracle)
        .search()
        .expect("ApplicationSearch succeeds on opaque Ref");
    assert_eq!(plans.len(), 1);
    let plan = &plans[0];
    assert_eq!(plan.held, 1, "opaque unit must never be inlined");
    assert_eq!(plan.retained_callees, vec![opaque_key]);
    assert!(
        plan.plan.arena.at(plan.plan.root).names_a_kernel(),
        "opaque Ref must survive in the resulting arena"
    );
    assert_eq!(
        plan.plan.work.counts().row(Variance::X)[OpKind::Sin],
        8,
        "TileWork must carry the ABI CostMatrix counts (8 Sin ops), not the stub's 0"
    );

    // 3. `RowSearch::with_oracle` with native calls keeps the opaque Ref intact.
    let protocol = oracle.protocol(opaque_key).expect("host call protocol");
    let program = RowSearch::new(caller_arena.term(root), shape)
        .with_search(&expensive_calls)
        .with_oracle(&oracle)
        .extract_with_calls(protocol, None)
        .expect("RowSearch preserves opaque Ref cleanly");
    assert!(
        program.term.0.at(program.term.1).names_a_kernel(),
        "RowSearch must retain opaque Ref without inlining"
    );

    // 4. `Dwrt` over an opaque Ref returns `Err(OptimizationError::OpaqueRef)` cleanly
    // instead of panicking or differentiating a stub body.
    let mut diff_arena = ExprArena::new();
    let diff_ref = diff_arena.push_ref(opaque_ref);
    let axis = diff_arena.push_const(0.0);
    let dwrt_root = diff_arena.push_binary(OpKind::Dwrt, diff_ref, axis);

    assert_eq!(
        ApplicationSearch::new(&diff_arena, dwrt_root, extent)
            .model(&expensive_calls)
            .with_oracle(&oracle)
            .search()
            .err(),
        Some(OptimizationError::OpaqueRef(opaque_key))
    );
    assert_eq!(
        RowSearch::new(diff_arena.term(dwrt_root), shape)
            .with_oracle(&oracle)
            .extract(None)
            .err(),
        Some(OptimizationError::OpaqueRef(opaque_key))
    );
}

#[test]
fn ir_carrying_dylib_allows_inline_vs_call_choice_from_abi_cost_matrix() {
    let extent = [16u32, 4u32];
    let shape = LatticeShape::new(extent);
    let target = ObjectTarget::host();

    let callee = Kernel::x().add(&Kernel::y()).sin();
    let expected_matrix = callee
        .operations()
        .matrix(|h| h.known_range().map_or(DEFAULT_UNKNOWN_TRIPS, |r| r.len()));
    let aot_artifact = aot::compile(&callee, extent).expect("aot::compile callee");
    let base_static = aot_artifact.to_static_artifact(&callee);
    let entries = aot_artifact.code_entries(target.arch);

    let dir = TempDir::new("inline_vs_call");

    // Emit two IR-carrying `.dylib`/`.so` libraries with identical IR body and
    // machine code, differing ONLY in ABI `CostMatrix::call_overhead`.
    let load_with_overhead = |label: &str, call_overhead: u32| {
        let mut artifact = base_static.clone();
        artifact.contract.cost_matrix = Some(CostMatrix::from_operation_matrix(
            &expected_matrix,
            call_overhead,
        ));
        let unit = ObjectUnit::from_static_artifact(artifact, aot_artifact.digest, entries.clone());
        let obj = dir.path.join(format!("{label}.o"));
        let lib = dir
            .path
            .join(format!("lib{label}.{}", shared_ext(target.format)));
        write_object(&obj, target, &[unit]).expect("write .o");
        link_shared_object(target, &obj, &lib).expect("link shared object");
        let registry = LinkRegistry::new();
        // SAFETY: `lib` was just emitted and linked by this test from trusted AOT code.
        let loaded = unsafe { load_shared_object(&lib, &registry) }.expect("dlopen shared object");
        let kref = loaded[0]
            .unit
            .kernel_ref
            .clone()
            .expect("IR-carrying unit has KernelRef");
        (registry, kref)
    };

    let (reg_cheap, cheap_ref) = load_with_overhead("cheap_call", 0);
    let (reg_expensive, expensive_ref) = load_with_overhead("expensive_call", 50_000);

    // Search model where invocation price = 1 * calls + call_overhead (body weight = 0):
    // - cheap (`call_overhead = 0`): call price = 1 < inline price (`Add + Sin`) -> CALL wins!
    // - expensive (`call_overhead = 50_000`): call price = 50_001 > inline price -> INLINE wins!
    let mut model = SearchModel::default();
    model.boundary.invoke = Weights {
        calls: 1,
        ..Weights::ZERO
    };
    let protocol = collapse_protocol();

    let build_caller = |kref: pixelflow_ir::KernelRef| {
        let mut a = ExprArena::new();
        let r = a.push_ref(kref);
        let seven = a.push_const(7.0);
        let root = a.push_binary(OpKind::Mul, r, seven);
        (a, root)
    };

    let (cheap_arena, cheap_root) = build_caller(cheap_ref.clone());
    let cheap_plans = ApplicationSearch::new(&cheap_arena, cheap_root, extent)
        .model(&model)
        .with_oracle(&reg_cheap)
        .search()
        .expect("cheap ApplicationSearch");
    assert_eq!(
        cheap_plans[0].held, 1,
        "low call_overhead must favor keeping the Ref call"
    );
    assert_eq!(cheap_plans[0].retained_callees, vec![cheap_ref.key()]);

    let cheap_row = RowSearch::new(cheap_arena.term(cheap_root), shape)
        .with_search(&model)
        .with_oracle(&reg_cheap)
        .extract_with_calls(protocol, None)
        .expect("cheap RowSearch");
    assert!(
        cheap_row.term.0.at(cheap_row.term.1).names_a_kernel(),
        "low call_overhead must retain Ref in RowSearch"
    );

    let (exp_arena, exp_root) = build_caller(expensive_ref);
    let exp_plans = ApplicationSearch::new(&exp_arena, exp_root, extent)
        .model(&model)
        .with_oracle(&reg_expensive)
        .search()
        .expect("expensive ApplicationSearch");
    assert_eq!(
        exp_plans[0].held, 0,
        "high call_overhead on IR-carrying unit must select the inline arm"
    );
    assert!(exp_plans[0].retained_callees.is_empty());

    let exp_row = RowSearch::new(exp_arena.term(exp_root), shape)
        .with_search(&model)
        .with_oracle(&reg_expensive)
        .extract_with_calls(protocol, None)
        .expect("expensive RowSearch");
    assert!(
        !exp_row.term.0.at(exp_row.term.1).names_a_kernel(),
        "high call_overhead on IR-carrying unit must inline in RowSearch"
    );

    // Compiling and executing both callers produces exact `7.0 * sin(x + y)` numbers.
    let eval_caller = |arena: ExprArena, root: pixelflow_ir::ExprId| {
        let kernel = Kernel::from_parts(arena, root);
        let compiled = jit_cache::compile(&kernel, shape).expect("compile caller");
        let (dummy_u, origin) = (0.0f32, [0.5f32, 0.5f32]);
        let ctx = [&raw const dummy_u, origin.as_ptr()];
        let mut out = vec![0.0f32; (extent[0] * extent[1]) as usize];
        // SAFETY: `compiled` was compiled for `shape` with 0 tables.
        unsafe {
            compiled
                .kernel
                .call(ctx.as_ptr(), out.as_mut_ptr(), extent[0] as usize);
        }
        out
    };
    let out_cheap = eval_caller(cheap_arena, cheap_root);
    let out_exp = eval_caller(exp_arena, exp_root);
    for row in 0..extent[1] {
        for col in 0..extent[0] {
            let idx = (row * extent[0] + col) as usize;
            let expected = 7.0 * ((col as f32 + 0.5) + (row as f32 + 0.5)).sin();
            assert!(
                (out_cheap[idx] - expected).abs() < 1e-4,
                "cheap caller sample {idx}: got {}, expected {expected}",
                out_cheap[idx]
            );
            assert!(
                (out_exp[idx] - expected).abs() < 1e-4,
                "inlined caller sample {idx}: got {}, expected {expected}",
                out_exp[idx]
            );
        }
    }
}

#[test]
fn global_link_registry_round_trips_and_unregisters() {
    let global = LinkRegistry::global();

    let kernel = Kernel::x()
        .mul(&Kernel::constant(13.375))
        .add(&Kernel::y().mul(&Kernel::constant(-0.625)));
    let unit = global
        .register_kernel(&kernel, Vec::new())
        .expect("register in global registry");
    let pk = unit.contract.portable_key;
    let kref = unit.kernel_ref.expect("body-backed unit has KernelRef");

    assert!(global.lookup(pk).is_some());
    assert!(global.lookup_by_kernel_key(kref.key()).is_some());
    let oracle_contract = global
        .contract(kref.key())
        .expect("global registry serves LinkOracle");
    assert!(oracle_contract.inlineable);
    assert_eq!(oracle_contract.variance, Variance::COORDS);

    assert!(global.unregister(pk).is_some());
    assert!(global.lookup(pk).is_none());
}
