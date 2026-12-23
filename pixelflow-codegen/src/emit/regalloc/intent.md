# pixelflow-codegen/src/emit/regalloc

**Is.** The [native allocator](../intent.md) that preserves selected values across every read under machine constraints.

[Module map](../../../../docs/MODULES.md) · [Allocator interface](mod.rs) · [Register-file declarations](../register_file.rs)

## Owns
- [Resources](resource.rs) include backend-branded registers, leases, frame slots and frame size.
  `Pool::mint` creates register tokens. `Leases::new` lends them. An encoder only borrows from a lease.
- [Linear scan](local.rs) binds instructions, joins branch paths, places spills and reloads, and manages
  rematerialization and loop carries. [Policy](policy.rs) selects carries.
  It asks `Prices` what a carry, an eviction and a body's reserve are worth. The model's `allocation` rows
  [answer from outside `emit/`](../../prices.rs), so the allocator names no optimizer.
- A spill store goes after the definition. A store placed at eviction might execute in only one arm.
  For a distant slot, `Life::free_general` and `Scan::free_general_at_entry` record which address register
  was actually free at that point. `Pool::past` lends it for the inserted store.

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
- [Register pressure](../../../tests/register_pressure.rs), [deep frames](../../../tests/deep_frame.rs),
  [residency](../../../tests/residency.rs), [loop values](../../../tests/loops.rs) and
  [stack probes](../../../tests/stack_probe.rs) observe execution, including branches and repeated reads.
- [Allocation rows](../../allocation_tests.rs) reach the scan from a trial model. A reprice moves registers and no value.
- The [emit boundary](../../../../scripts/check-emit-boundary.sh) keeps allocation out of the schedule.

## Behind
- The [ABI smoke test](../../../tests/collapse_abi_smoke.rs) exercises kernel calls.
  It does not independently seed and verify every callee-saved register.

## Decided in
[Selection constraints](../../../../docs/archive/plans/2026-10-08-selection-is-a-phase.md)
· [Allocation escape hatches](../../../../docs/archive/plans/2026-09-01-register-allocation-escape-hatches.md)
· [As-if tests](../../../../docs/process/2026-10-13-tests-check-the-as-if-contract.md)
