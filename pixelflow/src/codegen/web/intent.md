# pixelflow/src/codegen/web

**Is.** The browser artifact compiler that shares one optimized pixel expression and linked data layout between Wasm SIMD128 and fragment WGSL.

[Module map](../../../../docs/MODULES.md) · [Codegen](../intent.md)
· [Exports and binding layout](mod.rs) · [WebGPU device](../webgpu/intent.md)

## Owns
- `pixels(kernel, extent, args)` maps caller uniforms into canonical slots, checks table lengths and
  copies captured tables into a contiguous little-endian image. The [common backend](../backend.rs)
  optimizes and relinks the graph against its expanded signature.
- The [SIMD128 emitter](wasm.rs) implements [shared selection](../selection.rs) with typed locals
  and single-pass operand-stack elision (`LocalSet(x); LocalGet(x)` folds to `LocalTee(x)` and
  unread locals drop during compaction). It uses lane loads (`v128.load32_lane`), full-vector
  stores (`v128.store`), and `i32x4.all_true` + `i32.eqz` false-arm guards on baseline SIMD128, and
  adds crate-internal `SimdProfile::Relaxed` (`f32x4.relaxed_madd`, `f32x4.relaxed_nmadd`,
  `f32x4.relaxed_min`/`max`, `i32x4.relaxed_trunc_f32x4_s`, and `i32x4.relaxed_laneselect` for
  proven canonical lane masks). `MulAdd`/`NegMulAdd` round twice on Wasm Baseline (`f32x4.mul` +
  `f32x4.add`/`f32x4.sub`) and may round once or twice on Wasm Relaxed (`f32x4.relaxed_madd`/
  `f32x4.relaxed_nmadd`, per the Wasm Relaxed SIMD spec depending on host CPU); both stay within
  PixelFlow's documented precision tolerance rather than guaranteeing single rounding everywhere.
  It keeps a lookup (`i8x16.swizzle`), a bit count (`i8x16.popcnt`), and a lane-invariant `BitMatOr`
  (two `i8x16.swizzle` over nibble tables of its columns' ors), and lowers with `LoweringTarget::WASM`
  so `atan2` uses exact `f32x4.div` ratios instead of `1.0 / d * n`. A saturating add and `BitMatXor`
  arrive as word arithmetic.
  Both module ABIs use the [row scheduler](../schedule/rows.rs). An exact counted reduction
  uses an i32 loop local and converts it to a lane only when the body reads the coordinate.
  A value live across a back edge must survive the loop. Every compiled width is a multiple of 4 lanes.
- [WGSL generation](../wgsl.rs) consumes the same argument and table order and specializes
  the [sample body](../shader.rs) to a fragment position using `LoweringTarget::GPU` for domain-guarded
  native SFU transcendentals and direct 2D clamped gathers. It keeps a bit count (`countOneBits`) and
  receives lookups, saturating adds and bit matrix products as word arithmetic. Tables are declared
  as words (`array<u32>`), which preserves a NaN payload in a table entry.

## Never
- Cross-compilation works on a build host or in Wasm without native ISA detection.
  Device submission belongs to [WebGPU](../webgpu/intent.md) and browser integration to the
  [runtime](../../../../pixelflow-runtime/src/platform/web/intent.md).
- A skipped arm cannot issue a trapping gather. Mixed SIMD masks require the work of both demanded arms.

## Contract
- `Pixels::slots` maps each caller argument into `args`. [Bindings](../../../../pixelflow/src/ir/bindings.rs)
  preserve captured defaults and refuse to expose a block containing an unset open argument.
- `Pixels::wasm` emits portable SIMD128 importing shared `env.memory`. `minimum_pages` sizes it
  in 64 KiB pages. `collapse(first_row, exclusive_end, tables, args, output)` takes byte addresses
  and writes a stripe.
- `Pixels::wgsl` emits a fullscreen triangle and fragment shader. Bindings 0 and 1 hold arguments
  and tables respectively. The low byte of the packed result is red.
- `executable` uses a separate table directory, sample origin and output pitch.
  The [wasm32 executable adapter](executable.rs) exposes this form through `crate::emit`, probing
  Relaxed SIMD once per process via `jit.supports_relaxed_simd` (implemented in
  [wasi.js](../../../../pixelflow-runtime/src/platform/web/wasi.js) with `WebAssembly.validate`) to
  select `SimdProfile::Relaxed` (cost/search model and instruction emission) when the browser
  supports it and `SimdProfile::Baseline` otherwise.

## Enforced by
- [Module tests](mod.rs) cover argument ordering, unset uniforms, table guards, typed masks,
  memory size, partial batches, and Baseline/Relaxed SIMD execution under Node.js. See the
  [Foldlight browser client](../../../../pixelflow-runtime/examples/foldlight/web/README.md)
  for both artifact formats.

## Behind
- The Baseline and Relaxed SIMD execution tests require Node.js and opt-in ignored tests.
  [Presubmit](../../../../.github/workflows/rust.yaml) runs them under Node on Linux.
  [Wasm AOT](aot.rs) has no linked native tier.

## Decided in
[Backend meaning](../../../../docs/DENOTATION.md#10-the-backend)
· [Mask semantics](../../../../docs/DENOTATION.md#4-mask-and-the-conditional)
· [Shared search and target choices](../../../../docs/MASTER_PLAN.md#shared-search-and-target-decisions)
