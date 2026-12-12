# pixelflow-runtime/src/testing

**Is.** Test-only flat-colour scene fixtures standing where the application stands in
the pull: `black_scene`/`constant_scene` build the smallest `Scene` there is, a
constant kernel compiled at a frame's extent (DENOTATION §5).

## Owns
- The flat-colour `Scene`: `constant_scene(rgba, frame)` and `black_scene(frame)`,
  four constant channel kernels bound to nothing.
- Nothing about the language, the platform or what a lane means; the fixture
  borrows those from `pixelflow-graphics`.

## Never
- No terminal logic, no SIMD, lane or width, no OS call: a scene comes from
  `pixelflow_graphics::render::scene::compile_platform_packed`, never by hand.
- No production path depends on it: only `#[cfg(test)]` code in this crate names
  `crate::testing`.

## Contract
`mod.rs` declares `scene` and re-exports `black_scene`.
`lib.rs` gates the module behind `#[cfg(test)] pub(crate) mod testing;`.

## Enforced by
- `#[cfg(test)] pub(crate) mod testing;` in `lib.rs` keeps this module out of
  non-test builds and out of the crate's public API.
- desloppify `tests-target-the-contract` (`test_only_api`: "a fixture made for
  tests") judges test files, not this module's place under `src/`.

## Behind
- `constant_scene` has the body of `pixelflow_graphics::render::scene::constant_platform_scene`,
  which the graphics crate already offers. `black_scene` has five call sites,
  all in `#[cfg(test)]` modules (`engine_core.rs`, `engine_troupe.rs`,
  `coordinator_node.rs` twice, `render_coordinator.rs`); they call the graphics
  function directly and this module goes.
- The runtime's real injection seam is `PlatformOps` behind `PlatformActor`, driven
  by a mock in `tests/platform_actor_tests.rs`. A test of an engine actor takes
  that shape, not a recorder in `src/`.
- No plan or Linear issue names this module yet.

## Decided in
`desloppify/skills/behavioral-contracts/SKILL.md` ("Tests only ever see the
production API"), `docs/process/2026-10-13-tests-check-the-as-if-contract.md`. No
plan decides this module's existence.
