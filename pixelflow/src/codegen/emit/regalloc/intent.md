# pixelflow/src/codegen/emit/regalloc

**Is.** The [native allocator](../intent.md) that preserves selected values across every read under machine constraints.

[Module map](../../../../../docs/MODULES.md) · [Allocator interface](mod.rs) · [Register-file declarations](../register_file.rs)

## Owns
- [Resources](resource.rs) include backend-branded registers, leases, frame slots and frame size.
  `Pool::mint` creates register tokens. `Leases::new` lends them. An encoder only borrows from a lease.
- [Linear scan](local.rs) binds instructions, joins branch paths, places spills and reloads, and manages
  rematerialization and loop carries. [Policy](policy.rs) selects carries.
  The model's [allocation rows](../../../../../pixelflow/src/search/egraph/decision/allocation.rs)
  [answer through `Prices` outside `emit/`](../../prices.rs), so the allocator names no optimizer.
  The rows rank overlapping carry scopes, carries and eviction ties, read and parameter ordering,
  competing loop homes, ready moves and flushes. They compare reusable registers, physical numbers
  and equivalent destructive encodings, deferred definitions against spillable ones, and available
  frame slots. Only simultaneously free locations and dependency-ready moves compete.
- A spill store goes after the definition or at a completed enclosing loop's exit. The model ranks
  only points that dominate subsequent reloads. A store placed at eviction might execute in only one arm.
  For a distant slot, `Life::free_general` and `Scan::free_general_at_entry` record which address register
  was actually free at that point. `Pool::past` lends it for the inserted store.

- On an outer NEON row with definitions, the C entry owns preservation of
  the additional register banks (`CALLER_FILE`). A leaf (`FILE`) only gets
  volatile registers. A standalone C entry (`STANDALONE_FILE`) may declare
  lazily callee-saved registers (`RegisterFile::with_callee_saved`); the scan
  strictly prefers volatile registers at equal reuse priority and reports the
  written callee-saved subset through `FrameBytes::saved` so `Enter`/`Ret`
  save and restore only touched pairs (zero overhead when none are written).
  [Call masks](local.rs) include loop carries and exclude a newly bound
  destination. [Writes](resource.rs) include tied updates, register copies,
  rematerialization and late spill addresses. See the
  [call cost contract](../../../../../docs/COMPILER_PATHS.md#what-competes-at-a-kernel-boundary).

## Never
- [Selection](../select.rs) and the [machine builder](../build.rs) express fixed constraints as operands.
  They cannot reserve an unnamed scratch register. A reload produces a new value.
- No inference about an expression, mask domain or lattice belongs here. The input consists of
  machine classes, live ranges, control flow and operand constraints.
- [Wasm SIMD128](../../web/intent.md) reuses typed locals under a different storage model.
  Its emitter has no access to native leases.

## Contract
- `RegisterAllocator::allocate` maps a selected `Function` to `Allocated` inside the emitter.
  `LinearScan` implements the allocator and acts as the pass between selection and assembly.
- Distinct simultaneously live values need distinct locations. The scan binds each instruction as it
  places it. The non-copyable `Reg` and `Lease` types tie `In`, `Out` and `InOut` to the owning backend.
- Exceeding `MAX_FRAME` returns `BudgetExceeded`. An impossible register requirement is a selection
  invariant violation and panics with the instruction. Neither case permits borrowing an untracked register.

## Enforced by
- [Register pressure](../../pipeline/tests/register_pressure.rs), [deep frames](../../../tests/deep_frame.rs),
  [residency](../../../tests/residency.rs), [loop values](../../../tests/loops.rs),
  [stack probes](../../../tests/stack_probe.rs) and
  [NEON callee-saved ABI verification](../../../tests/callee_saved_neon.rs) observe execution,
  including branches, repeated reads, and live AAPCS64 `d8..d15`/`x19..x28`/`x29`/`sp` preservation.
- [Allocation rows](../../allocation_tests.rs) reach the scan from a trial model. A reprice moves registers and no value.
- The [emit boundary](../../../../../scripts/check-emit-boundary.sh) keeps allocation out of the schedule.

## Behind
- The [ABI smoke test](../../../tests/collapse_abi_smoke.rs) exercises kernel calls on x86-64 and aarch64;
  independent inline-asm callee-save canary verification is implemented for aarch64 NEON in
  [callee_saved_neon.rs](../../../tests/callee_saved_neon.rs) (x86-64 allocates caller-saved registers only).

## Decided in
[Selection constraints](../../../../../docs/archive/plans/2026-10-08-selection-is-a-phase.md)
· [Allocation escape hatches](../../../../../docs/archive/plans/2026-09-01-register-allocation-escape-hatches.md)
· [As-if tests](../../../../../docs/process/2026-10-13-tests-check-the-as-if-contract.md)
