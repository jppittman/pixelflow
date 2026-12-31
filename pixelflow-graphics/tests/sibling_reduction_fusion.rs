//! Regression tests and 256x256 release JIT benchmark for co-ranging sibling
//! reduction fusion (`noise::fbm`, `Map::curl`, `Map::refract`,
//! `scene3d::height_normal`, `sdf::aa`, and disjoint-body independent siblings).

use std::time::Instant;

use pixelflow_codegen::aot;
use pixelflow_codegen::jit_cache;
use pixelflow_codegen::linker::IsaTag;
use pixelflow_core::Kernel;
use pixelflow_graphics::coord::Map;
use pixelflow_graphics::noise;
use pixelflow_graphics::scene3d::{self, Plane, Ray};
use pixelflow_graphics::sdf;
use pixelflow_ir::fold::Monoid;
use pixelflow_ir::{LatticeShape, Uniform};

const W: u32 = 256;
const H: u32 = 256;

fn fbm_field() -> Kernel {
    noise::fbm_noise(1.5).at(
        Kernel::x().mul(&Kernel::constant(0.02)),
        Kernel::y().mul(&Kernel::constant(0.02)),
    )
}

fn warped_field() -> Kernel {
    noise::warped_noise(1.25, 0.6, 2.0).at(
        Kernel::x().mul(&Kernel::constant(0.02)),
        Kernel::y().mul(&Kernel::constant(0.02)),
    )
}

/// Two independent co-ranging `[0, n)` reductions in the same scope whose
/// bodies share zero computed binder-dependent definitions (only the loop
/// binder itself).
fn disjoint_siblings_kernel() -> Kernel {
    let x = Kernel::x().mul(&Kernel::constant(0.02));
    let y = Kernel::y().mul(&Kernel::constant(0.02));
    let lo = Kernel::constant(0.0);
    let hi = Uniform::new(8.0).kernel();

    let a = Kernel::over_values(Monoid::SUM, &lo, &hi, |k| {
        let denom = k.add(&Kernel::constant(1.0));
        let phase = x
            .mul(&denom)
            .add(&y.mul(&Kernel::constant(0.31)))
            .add(&Kernel::constant(0.13));
        phase.sin().div(&denom)
    });
    let b = Kernel::over_values(Monoid::SUM, &lo, &hi, |k| {
        let freq = k.mul(&Kernel::constant(0.73)).add(&Kernel::constant(2.3));
        let denom = k.mul(&Kernel::constant(0.5)).add(&Kernel::constant(1.5));
        let phase = y
            .mul(&freq)
            .sub(&x.mul(&Kernel::constant(0.47)))
            .sub(&Kernel::constant(0.37));
        phase.cos().div(&denom)
    });
    a.add(&b)
}

fn benchmark_kernels() -> Vec<(&'static str, usize, Kernel)> {
    let fbm = fbm_field();

    let curl = Map::curl(&fbm, 10.0);
    let curl_kernel = curl.u().add(curl.v());

    let refract = Map::refract(&fbm, 10.0);
    let refract_kernel = refract.u().add(refract.v());

    let ray = Ray::through_screen(W as f32, H as f32);
    let hit = Plane::at_height(Kernel::constant(-1.0)).hit(&ray);
    let normal = scene3d::height_normal(&fbm, &hit);
    let height_normal_kernel = normal[0].add(&normal[1]).add(&normal[2]);

    let aa_kernel = sdf::aa(&fbm);

    let warped = warped_field();
    let w_curl = Map::curl(&warped, 10.0);
    let w_curl_kernel = w_curl.u().add(w_curl.v());
    let w_refract = Map::refract(&warped, 10.0);
    let w_refract_kernel = w_refract.u().add(w_refract.v());
    let w_normal = scene3d::height_normal(&warped, &hit);
    let w_height_normal_kernel = w_normal[0].add(&w_normal[1]).add(&w_normal[2]);
    let w_aa_kernel = sdf::aa(&warped);

    vec![
        ("fbm", 1, fbm),
        ("Map::curl(fbm)", 1, curl_kernel),
        ("Map::refract(fbm)", 1, refract_kernel),
        ("height_normal(fbm)", 1, height_normal_kernel),
        ("sdf::aa(fbm)", 1, aa_kernel),
        ("warped", 2, warped),
        ("Map::curl(warped)", 2, w_curl_kernel),
        ("Map::refract(warped)", 2, w_refract_kernel),
        ("height_normal(warped)", 2, w_height_normal_kernel),
        ("sdf::aa(warped)", 2, w_aa_kernel),
        ("disjoint_siblings", 1, disjoint_siblings_kernel()),
    ]
}

struct JitEval {
    out: Vec<f32>,
    code_bytes: usize,
    min_ms: f64,
    median_ms: f64,
    max_ms: f64,
    chk: u64,
}

fn eval_jit(kernel: &Kernel) -> JitEval {
    let shape = LatticeShape::new([W, H]);
    let linked = jit_cache::compile(kernel, shape).expect("jit compile");
    let code_bytes = linked.kernel.as_bytes().len();

    let mut out = vec![0.0f32; (W * H) as usize];
    let uniforms: Vec<f32> = linked
        .uniforms
        .iter()
        .map(|u| u.default.unwrap_or(0.0))
        .collect();
    let origin = [0.0f32, 0.0f32];
    let mut ctx: Vec<*const f32> = Vec::new();
    assert!(
        linked.buffers.is_empty(),
        "benchmark kernels use no external buffers"
    );
    if !uniforms.is_empty() {
        ctx.push(uniforms.as_ptr());
    } else {
        ctx.push(core::ptr::null());
    }
    ctx.push(origin.as_ptr());

    // Warmup
    unsafe {
        linked
            .kernel
            .call(ctx.as_ptr(), out.as_mut_ptr(), W as usize);
    }

    let mut times = Vec::with_capacity(30);
    for _ in 0..30 {
        let start = Instant::now();
        unsafe {
            linked
                .kernel
                .call(ctx.as_ptr(), out.as_mut_ptr(), W as usize);
        }
        times.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    let min_ms = times[0];
    let median_ms = (times[14] + times[15]) * 0.5;
    let max_ms = times[29];

    let mut chk = 0xcbf2_9ce4_8422_2325u64;
    for &v in &out {
        chk ^= u64::from(v.to_bits());
        chk = chk.wrapping_mul(0x0000_0100_0000_01b3);
    }
    JitEval {
        out,
        code_bytes,
        min_ms,
        median_ms,
        max_ms,
        chk,
    }
}

fn wgsl_loop_count(kernel: &Kernel) -> usize {
    let pixels = pixelflow_codegen::web::pixels(kernel, [W, H], &[]).expect("web pixels");
    let wgsl = pixels.wgsl().expect("wgsl");
    wgsl.matches("loop {").count()
}

fn tier_name(isa: IsaTag) -> &'static str {
    match isa {
        IsaTag::Avx2 => "avx2",
        IsaTag::Avx512 => "avx512",
        IsaTag::Neon => "neon",
    }
}

fn tier_code_bytes(artifact: &aot::Artifact, isa: IsaTag) -> usize {
    artifact
        .tier_bytes(isa)
        .unwrap_or_else(|| panic!("missing AOT tier bytes for {}", tier_name(isa)))
        .len()
}

#[test]
fn derivative_noise_kernels_fuse_on_all_native_tiers_and_web() {
    let kernels = benchmark_kernels();
    let mut base_bytes: std::collections::HashMap<(&'static str, &'static str), usize> =
        std::collections::HashMap::new();

    for (name, expected_loops, kernel) in &kernels {
        let artifact = aot::compile(kernel, [W, H])
            .unwrap_or_else(|e| panic!("aot::compile failed for {name}: {e}"));
        for isa in [IsaTag::Avx2, IsaTag::Avx512, IsaTag::Neon] {
            let bytes = tier_code_bytes(&artifact, isa);
            assert!(bytes > 0, "{name} on {} emitted empty code", tier_name(isa));
            if *name == "fbm" || *name == "warped" {
                base_bytes.insert((name, tier_name(isa)), bytes);
            } else if name.contains("(fbm)") {
                let base = base_bytes[&("fbm", tier_name(isa))];
                // Unfused fbm derivatives expand to 1.62x-2.12x base code size;
                // fused derivatives stay in 1.20x-1.43x across all three tiers.
                assert!(
                    bytes * 100 < base * 155,
                    "{name} on {} emitted {bytes} B (> 1.55x fbm's {base} B), indicating split loops",
                    tier_name(isa)
                );
            } else if name.contains("(warped)") {
                let base = base_bytes[&("warped", tier_name(isa))];
                // Unfused warped derivatives expand to 2.17x-2.41x base code
                // size, and the 4/10 AVX2 cap splits them to 1.48x-1.54x.
                // Always-fuse stays in 1.31x-1.37x (AVX2), 1.41x-1.48x
                // (AVX-512), and 1.29x-1.34x (NEON).
                let max_pct = match isa {
                    IsaTag::Avx2 | IsaTag::Neon => 145,
                    IsaTag::Avx512 => 155,
                };
                assert!(
                    bytes * 100 < base * max_pct,
                    "{name} on {} emitted {bytes} B (> {}.{:02}x warped's {base} B), indicating split loops",
                    tier_name(isa),
                    max_pct / 100,
                    max_pct % 100,
                );
            }
        }

        let pixels = pixelflow_codegen::web::pixels(kernel, [W, H], &[]).expect("web pixels");
        let wgsl = pixels.wgsl().expect("wgsl");
        let loops = wgsl.matches("loop {").count();
        assert_eq!(
            loops, *expected_loops,
            "{name} should emit {expected_loops} fused reduction loop(s) in WGSL, got {loops}"
        );
        // Verify WebAssembly SIMD128 emission also succeeds for fused multi-accumulator loops.
        let wasm = pixels.wasm().expect("wasm");
        assert!(!wasm.is_empty(), "{name} wasm module must be non-empty");
    }
}

#[test]
fn sdf_aa_and_map_curl_jit_output_is_finite_and_in_range() {
    let fbm = fbm_field();

    let aa = sdf::aa(&fbm);
    let aa_eval = eval_jit(&aa);
    assert!(
        aa_eval
            .out
            .iter()
            .all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)),
        "sdf::aa(fbm) coverage must be finite and in [0, 1]"
    );

    let curl = Map::curl(&fbm, 10.0);
    let curl_sum = curl.u().add(curl.v());
    let curl_eval = eval_jit(&curl_sum);
    assert!(
        curl_eval.out.iter().all(|&v| v.is_finite()),
        "Map::curl(fbm) output must be finite"
    );

    let warped = warped_field();
    let warped_aa = sdf::aa(&warped);
    let warped_aa_eval = eval_jit(&warped_aa);
    assert!(
        warped_aa_eval
            .out
            .iter()
            .all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)),
        "sdf::aa(warped) coverage must be finite and in [0, 1]"
    );

    let disjoint = disjoint_siblings_kernel();
    let disjoint_eval = eval_jit(&disjoint);
    assert!(
        disjoint_eval.out.iter().all(|&v| v.is_finite()),
        "disjoint_siblings output must be finite"
    );
}

#[test]
#[ignore = "release JIT benchmark (run with --release -- --ignored --nocapture)"]
fn bench_sibling_reduction_fusion() {
    println!(
        "{:<22} {:>4} {:>7} {:>7} {:>7} {:>10} {:>10} {:>10} {:>10} {:>18}",
        "kernel",
        "wgsl",
        "avx2_B",
        "a512_B",
        "neon_B",
        "jit_B",
        "min_ms",
        "median_ms",
        "max_ms",
        "chk"
    );
    for (name, _expected_loops, kernel) in benchmark_kernels() {
        let artifact = aot::compile(&kernel, [W, H]).expect("aot compile");
        let avx2_b = tier_code_bytes(&artifact, IsaTag::Avx2);
        let avx512_b = tier_code_bytes(&artifact, IsaTag::Avx512);
        let neon_b = tier_code_bytes(&artifact, IsaTag::Neon);
        let wgsl_loops = wgsl_loop_count(&kernel);
        let eval = eval_jit(&kernel);
        println!(
            "{name:<22} {wgsl_loops:>4} {avx2_b:>7} {avx512_b:>7} {neon_b:>7} {:>10} {:>10.3} {:>10.3} {:>10.3} {:#018x}",
            eval.code_bytes, eval.min_ms, eval.median_ms, eval.max_ms, eval.chk
        );
    }
}
