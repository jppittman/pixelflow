//! Regression tests and 256x256 release JIT benchmark for co-ranging sibling
//! reduction fusion (`noise::fbm`, `Map::curl`, `Map::refract`,
//! `scene3d::height_normal`, and `sdf::aa`).

use std::time::Instant;

use pixelflow_codegen::jit_cache;
use pixelflow_core::Kernel;
use pixelflow_graphics::coord::Map;
use pixelflow_graphics::noise;
use pixelflow_graphics::scene3d::{self, Plane, Ray};
use pixelflow_graphics::sdf;
use pixelflow_ir::LatticeShape;

const W: u32 = 256;
const H: u32 = 256;

fn fbm_field() -> Kernel {
    noise::fbm_noise(1.5).at(
        Kernel::x().mul(&Kernel::constant(0.02)),
        Kernel::y().mul(&Kernel::constant(0.02)),
    )
}

fn benchmark_kernels() -> Vec<(&'static str, Kernel)> {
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

    vec![
        ("fbm", fbm),
        ("Map::curl(fbm)", curl_kernel),
        ("Map::refract(fbm)", refract_kernel),
        ("height_normal(fbm)", height_normal_kernel),
        ("sdf::aa(fbm)", aa_kernel),
    ]
}

fn eval_jit(kernel: &Kernel) -> (Vec<f32>, usize, f64, f64, f64, u64) {
    let shape = LatticeShape::new([W, H]);
    let t0 = Instant::now();
    let linked = jit_cache::compile(kernel, shape).expect("jit compile");
    let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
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
    let median_ms = (times[14] + times[15]) * 0.5;
    let min_ms = times[0];

    let mut chk = 0xcbf2_9ce4_8422_2325u64;
    for &v in &out {
        chk ^= u64::from(v.to_bits());
        chk = chk.wrapping_mul(0x0000_0100_0000_01b3);
    }
    (out, code_bytes, compile_ms, median_ms, min_ms, chk)
}

fn wgsl_loop_count(kernel: &Kernel) -> usize {
    let pixels = pixelflow_codegen::web::pixels(kernel, [W, H], &[]).expect("web pixels");
    let wgsl = pixels.wgsl().expect("wgsl");
    wgsl.matches("loop {").count()
}

#[test]
fn derivative_fbm_kernels_fuse_into_single_loop() {
    for (name, kernel) in benchmark_kernels() {
        let pixels = pixelflow_codegen::web::pixels(&kernel, [W, H], &[]).expect("web pixels");
        let wgsl = pixels.wgsl().expect("wgsl");
        let loops = wgsl.matches("loop {").count();
        assert_eq!(
            loops, 1,
            "{name} should emit exactly 1 fused reduction loop in WGSL, got {loops}"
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
    let (aa_out, _, _, _, _, _) = eval_jit(&aa);
    assert!(
        aa_out
            .iter()
            .all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)),
        "sdf::aa(fbm) coverage must be finite and in [0, 1]"
    );

    let curl = Map::curl(&fbm, 10.0);
    let curl_sum = curl.u().add(curl.v());
    let (curl_out, _, _, _, _, _) = eval_jit(&curl_sum);
    assert!(
        curl_out.iter().all(|&v| v.is_finite()),
        "Map::curl(fbm) output must be finite"
    );
}

#[test]
#[ignore = "release JIT benchmark (run with --release -- --ignored --nocapture)"]
fn bench_sibling_reduction_fusion() {
    println!(
        "{:<20} {:>5} {:>10} {:>10} {:>10} {:>10} {:>18}",
        "kernel", "loops", "code_bytes", "compile_ms", "median_ms", "min_ms", "chk"
    );
    for (name, kernel) in benchmark_kernels() {
        let loops = wgsl_loop_count(&kernel);
        let (_out, code_bytes, compile_ms, median_ms, min_ms, chk) = eval_jit(&kernel);
        println!(
            "{name:<20} {loops:>5} {code_bytes:>10} {compile_ms:>10.3} {median_ms:>10.3} {min_ms:>10.3} {chk:#018x}"
        );
    }
}
