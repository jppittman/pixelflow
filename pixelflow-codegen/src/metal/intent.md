# Metal

**Is.** The macOS device backend for compiled scalar and packed grids.

## Owns
- Metal syntax, grid and tile coordinates, resource binding, output stores,
  command submission and GPU execution timing. The shared selector in
  [shader.rs](../shader.rs) emits the sample body for Metal and WGSL.
- Tables bound as words (`uint`); a real read reinterprets the word it loaded.
- The native bridge in `device.m` and its Rust lifetime wrappers.

## Never
- Choose terminal geometry, frame cadence or application presentation policy.

## Contract
- A grid thread computes one sample. The program owns its resources through
  completion. A surface uses the declared extent, pitch and BGRA byte order.
- A completed plane owns its detached output. A staged program can accept it
  as an immutable input only at its declared extent and on the same device.
- Report device, compilation and execution failures to the caller.

## Enforced by
- CPU versus Metal comparisons for packed colours and Foldlight frames.

## Behind
- Hardware comparisons require a Mac with a Metal device.

## Decided in
- `docs/MASTER_PLAN.md` and `docs/DENOTATION.md` section 7.
