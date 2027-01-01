# pixelflow/src/codegen/emit

**Is.** Instruction selection and emission for a scoped schedule.

[Module map](../../../../docs/MODULES.md) · [Target boundary](../intent.md) · [Machine and backend traits](mod.rs)

## Owns
- [Machine dispatch](dispatch.rs) chooses `Avx2`, `Avx512` or `Neon` from the supplied [target](../isa/intent.md).
  Each `IsaBackend` selects instructions over virtual values. `Physical` supplies
  the [register file](register_file.rs), allocation constraints and binary encoding.
  [Shader dialects](shader.rs) emit [virtual instructions](source.rs) as MSL or WGSL.
  Device installation belongs to the lattice runtime.
- [Instruction selection](select.rs) implements the [shared selector](../selection.rs) over machine values.
  The [interleave rows](../../../../pixelflow/src/search/egraph/decision/interleave.rs) compare
  supported groups dividing a full column loop. NEON supports one, two or four vectors. Independent
  grouping leaves product order, reductions and tail stores alone.
  [Allocation](regalloc/intent.md) binds these to locations. `Assemble` resolves
  [labels and displacements](asm.rs) and writes the instruction stream and pool.
- [Scheduling](../program/counters.rs) checks the exact range before comparing the
  [counter rows](../../../../pixelflow/src/search/egraph/decision.rs). A counted reduction
  carries the accumulator and index. Only [an unchanged sample](build.rs) can recover
  that index for an address. A transformed sample still undergoes ordinary conversion.
  [Differential tests](tests/induction.rs) check exact bits for both choices.
- [AVX2](avx2.rs) and [AVX-512](avx512.rs) share [x86 encoding](x86_64.rs).
  [AArch64](aarch64.rs) supplies NEON. Its single-pass `Selection` lane representation defers pure constant
  leaves to emit 4-scalar `ConstPack` indexed-element `FMUL`/`FMLA`/`FMLS` and `#0.0` immediate compares
  without a second pass. Both change how an operand is encoded, never which op is emitted: selection
  emits the op it is given. `FABD` is `OpKind::AbsDiff` and `FACGT`/`FACGE` are the magnitude comparisons
  (`AbsGt`, `AbsGe`, and `AbsLt`, `AbsLe` with operands swapped), which the e-graph chooses by price; a
  tier without those instructions emits each op's meaning. `IsaBackend::NATIVE` names the optional word
  operations a tier has instructions for: `Lookup` and `BitMatOr` (as two `vpshufb` on x86 and two `tbl` on NEON
  over the ors of its columns) on every tier, plus `Popcount` and `UAddSat` on NEON. `native_ops(target)` adds what `feature_ops` gives each of the target's
  optional features: `BitMatXor` for GFNI (`vgf2p8affineqb`) and `Popcount` for VPOPCNTDQ (`vpopcntd`, AVX-512 only). [Executable storage](executable.rs) owns native page lifetimes.

## Never
- Optimization, the traversal and branch ownership are settled by the [pipeline](../pipeline.rs)
  and [schedule](../program/intent.md). An encoder cannot revisit search or walk a schedule submodule.
- Selection states fixed ABI and instruction constraints on values. The allocator chooses every allocatable register.
  An encoder borrows `In`, `Out` or `InOut`. A fixed field in an instruction word creates no extra operand.

## Contract
- The target supplies lane count and `native_ops` to the shared scheduler. [Legalization](../../../../pixelflow/src/ir/passes/words.rs)
  writes an optional operation outside that set, or a lookup or `BitMatOr` whose table varies by lane, as word
  arithmetic. A fold's step is no node, so [selection](../selection.rs) expands a saturating one itself.
  Every other word operation reaches the encoder as itself. `Link::machine` checks the schedule width and runs `Select<Selector<B>> → LinearScan → Assemble`.
  `Function` carries typed operands. `Selected` and `Bound` distinguish the two instruction stages.
- The low-level `compile` returns a `CompileResult` with traffic observations.
  `CompiledKernel::call` takes context, output address and pitch for the entire extent.
  SIMD values stay inside the call. `as_bytes` exposes emitted code for inspection.
- [AOT linkage](../aot.rs) supplies `StaticKernel` for linked text. [JIT compilation](../jit_cache.rs)
  supplies executable pages. The [Wasm adapter](../web/executable.rs) occupies the same export on wasm32.

## Enforced by
- [Builder checks](build.rs) validate definitions. Register-file declarations reject contradictory constraints.
  [Boundary checks](../../../../scripts/check-emit-boundary.sh) restrict emitter and assembler imports.
- [Large context offsets](../pipeline/tests/context_past_imm12.rs), [stack probing](../../tests/stack_probe.rs),
  [x86 edge cases](../../tests/edges_x86_64.rs) and the [collapse ABI](../../tests/collapse_abi_smoke.rs)
  exercise emitted instructions through calls.
- [Word-domain tests](../../tests/word_domain_jit.rs) compare word arithmetic, bit counts and bit matrices with Rust's integer
  arithmetic, bit for bit. Encoder tests in [x86](x86_64.rs) and [the machine module](mod.rs) check the
  VEX, EVEX and NEON bytes of word, table and bit matrix operations against the assembler's.

## Behind
- The CPU [lattice traversal](../program/lattice.rs) is constructed upstream of instruction selection.
  An out-of-range branch displacement is an assembly invariant failure and can panic.

## Decided in
[Backend denotation](../../../../docs/DENOTATION.md#10-the-backend)
· [Selection as a phase](../../../../docs/archive/plans/2026-10-08-selection-is-a-phase.md)
· [Pointers as values](../../../../docs/archive/plans/2026-09-22-a-pointer-is-a-value.md)
