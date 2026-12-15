# Metal

**Is.** The macOS device backend for compiled scalar and packed grids.

## Owns
- Lowering optimized expressions to Metal shading language, resource binding,
  command submission and GPU execution timing.
- The native bridge in `device.m` and its Rust lifetime wrappers.

## Never
- Choose terminal geometry, frame cadence or application presentation policy.

## Contract
- A grid thread computes one sample. The program owns its resources through
  completion. A surface uses the declared extent, pitch and BGRA byte order.
- Report device, compilation and execution failures to the caller.

## Enforced by
- CPU versus Metal comparisons for packed colours and Foldlight frames.

## Behind
- Hardware comparisons require a Mac with a Metal device.

## Decided in
- `docs/MASTER_PLAN.md` and `docs/DENOTATION.md` section 7.
