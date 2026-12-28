# What does a first frame cost when the search has already been done?

**On the sphere and the menu, 2 to 5 ms instead of 20 to 55 ms, and the
frames are bit-identical. On the portrait the question has no answer yet:
the only path in the tree that emits without searching refuses that scene.**

This is step 2 of the
[compile-ahead design](../compiler/2026-12-26-compile-ahead-schedule-at-runtime.md).
The design moves the search for a good expression to build time and leaves
run time to emit code for an expression already chosen. The tree can already
do the two halves in separate processes, so this measures them.

Reproduce with
`cargo run --release -p pixelflow-pipeline --example cold_start`
([source](../../pixelflow-pipeline/examples/cold_start.rs)).

## What was run

Three scenes, each at three sizes, each on three paths:

- **live** is what an application calls today, `compile_scene_with`. It
  searches and emits in the running process.
- **rows** compiles the same packed pixel kernel as one program with
  `compile_pixels`. It also searches and emits in the running process.
- **stored** searches in one process and writes the chosen expression to a
  file (`encode_pixels`). A second process reads the file and emits
  (`Drawing::new`, `Drawing::bind`). That second process never constructs
  the scene, and the report refuses to continue if it saturated anything.

Every row is a fresh process, because the compiler's caches are per process.
Each number is the median of three processes. A frame is drawn on one worker;
"frame ms" is the median of 15 draws after 3 warm-ups. Apple M2 Max, NEON,
release build, at `4055c3206` plus this report.

## Results

"To first call" is the time before the program can be asked for a frame:
the compile for live and rows; read, link and emit for stored. "Saturated"
counts searches and "emitted" counts native emissions, both from the first
call through the last frame. "Pixels" is a hash of the last frame.

| scene | extent | path | to first call ms | first frame ms | frame ms | saturated | emitted | pixels |
|---|---|---|---|---|---|---|---|---|
| sphere | 1280×720 | live | 39.1 | 2.611 | 2.297 | 1 | 1 | a67ae9b220c5bd76 |
| sphere | 1280×720 | rows | 25.5 | 32.334 | 2.795 | 3 | 2 | c8e259fbbd270ef7 |
| sphere | 1280×720 | stored | 1.8 | 2.912 | 4.106 | 0 | 1 | c8e259fbbd270ef7 |
| sphere | 1920×1080 | live | 35.5 | 10.297 | 9.860 | 1 | 1 | 4b82ea7917c76ed9 |
| sphere | 1920×1080 | rows | 23.2 | 25.144 | 6.780 | 3 | 2 | 87b4472ae204bd1f |
| sphere | 1920×1080 | stored | 1.8 | 9.672 | 6.934 | 0 | 1 | 87b4472ae204bd1f |
| sphere | 2560×1440 | live | 21.5 | 18.602 | 12.620 | 1 | 1 | 9ee627af5bec1a3f |
| sphere | 2560×1440 | rows | 32.6 | 42.994 | 13.049 | 3 | 2 | f1fd39d69e1ef6e1 |
| sphere | 2560×1440 | stored | 1.9 | 13.665 | 17.303 | 0 | 1 | f1fd39d69e1ef6e1 |
| menu | 960×480 | live | 54.1 | 2.747 | 2.735 | 1 | 1 | 52b659caa22e9b41 |
| menu | 960×480 | rows | 54.5 | 44.271 | 2.790 | 1 | 2 | 52b659caa22e9b41 |
| menu | 960×480 | stored | 2.9 | 3.426 | 2.824 | 0 | 1 | 52b659caa22e9b41 |
| menu | 1280×640 | live | 41.9 | 6.400 | 3.552 | 1 | 1 | 61520d54f601c341 |
| menu | 1280×640 | rows | 44.2 | 42.486 | 3.123 | 1 | 2 | 61520d54f601c341 |
| menu | 1280×640 | stored | 2.9 | 3.604 | 3.350 | 0 | 1 | 61520d54f601c341 |
| menu | 1920×960 | live | 48.4 | 7.032 | 4.786 | 1 | 1 | da096ed4afb21541 |
| menu | 1920×960 | rows | 39.9 | 35.369 | 4.410 | 1 | 2 | da096ed4afb21541 |
| menu | 1920×960 | stored | 5.2 | 10.167 | 5.001 | 0 | 1 | da096ed4afb21541 |
| portrait | 560×640 | live | 1457.8 | 577.110 | 657.491 | 1 | 1 | b020b7e0798eb6f4 |
| portrait | 560×640 | rows | refused: compile CPU pixel traversal: Optimization(Derivative("lower_dwrt: Dwrt's variable operand must be a real Const")) | | | | | |
| portrait | 560×640 | stored | refused: extract continuous field: Derivative("lower_dwrt: Dwrt's variable operand must be a real Const") | | | | | |
| portrait | 840×960 | live | 1537.0 | 1201.089 | 1119.618 | 1 | 1 | ac0f07a6a6665514 |
| portrait | 840×960 | rows | refused: compile CPU pixel traversal: Optimization(Derivative("lower_dwrt: Dwrt's variable operand must be a real Const")) | | | | | |
| portrait | 840×960 | stored | refused: extract continuous field: Derivative("lower_dwrt: Dwrt's variable operand must be a real Const") | | | | | |
| portrait | 1120×1280 | live | 2091.6 | 2114.739 | 1951.582 | 1 | 1 | de713891bab96eb4 |
| portrait | 1120×1280 | rows | refused: compile CPU pixel traversal: Optimization(Derivative("lower_dwrt: Dwrt's variable operand must be a real Const")) | | | | | |
| portrait | 1120×1280 | stored | refused: extract continuous field: Derivative("lower_dwrt: Dwrt's variable operand must be a real Const") | | | | | |

The stored path's first call, split, with what the build-side process paid:

| scene | extent | bake ms | saturated | bytes | read ms | link ms | emit ms |
|---|---|---|---|---|---|---|---|
| sphere | 1280×720 | 22.664 | 3 | 7140 | 0.045 | 0.190 | 1.579 |
| sphere | 1920×1080 | 29.430 | 3 | 7140 | 0.042 | 0.181 | 1.585 |
| sphere | 2560×1440 | 20.873 | 3 | 7140 | 0.053 | 0.196 | 1.606 |
| menu | 960×480 | 21.450 | 1 | 513983 | 0.133 | 0.611 | 2.130 |
| menu | 1280×640 | 29.735 | 1 | 513983 | 0.109 | 0.630 | 2.144 |
| menu | 1920×960 | 22.331 | 1 | 513983 | 0.173 | 1.022 | 3.963 |

## What this shows

1. **Emission alone is 1.6 to 4 ms on the two small scenes.** Read, link and
   emit together are 1.8 to 5.2 ms, against 21 to 55 ms for the live compile.
   The design predicted 1 to 2 ms; the sphere meets that and the menu is
   about twice it.
2. **The stored path did no search.** Zero saturations and one emission in
   every stored row.
3. **Stored and rows draw the same bits** at every size on both scenes. On
   the menu, live draws those bits too. On the sphere, live differs from the
   other two; the report does not say by how much.
4. **The rows path pays a second compile inside its first frame**, 25 to 45
   ms, and emits twice. Live and stored do not. Whatever it compiles there
   did not make its later frames measurably faster than stored's.
5. **Frame time does not separate the three paths.** Differences between
   paths at one size are smaller than the difference between this run and
   the one before it (the sphere at 1280×720 drew in 2.3 to 5.0 ms across
   the two runs on every path). This protocol cannot decide the design's
   first gate, which asks whether a stored scene draws as fast as a live
   one. That needs the paths interleaved in one process, as
   [lattice timing](../../pixelflow-pipeline/src/jit_bench/lattice.rs) does.
6. **The portrait cannot be stored today.** Both one-program paths refuse it
   with `lower_dwrt: Dwrt's variable operand must be a real Const`. Live
   compiles it. So the scene that motivated the design, at 1.5 to 2.1 s to
   first call, is the one this step could not measure, and the design's
   estimate of about 100 ms for its emission stays an estimate.
7. **One portrait frame costs about as much as half its compile or more**:
   0.66, 1.1 and 2.0 s per frame on one worker, against 1.5 to 2.1 s to
   compile. Moving the search to build time does nothing for that.

## Not measured

- x86. One machine, one target.
- More than one worker.
- A stored scene with cached planes. `encode_pixels` was given none, so
  stored and rows draw the whole picture as one program while live may place
  parts of it in planes.
- Why the sphere's live pixels differ from the one-program pixels.
- The game scene behind the 40-second report.

## Addendum, 2026-12-27: the portrait is no longer refused

The refusal in the tables above had one cause. A derivative's axis was a
number in the search's graph, so it shared a class with every expression equal
to zero, and extraction could hand back one of those for it. The axis is now a
parameter of the derivative's node (`ENode::Derivative`), and
`pixelflow-search/tests/derivative_axis_is_not_a_value.rs` reproduces the
refusal on a 20-node term.

One run of each mode at 560×640 after the change, not the medians of three the
tables use, so read the times as orders of magnitude:

| Mode | To first call (ms) | First frame (ms) | Frame (ms) | Saturated | Emitted | Pixels |
|---|---|---|---|---|---|---|
| live | 1185.1 | 522.6 | 520.0 | 1 | 1 | b020b7e0798eb6f4 |
| rows | 904.2 | 1375.7 | 684.2 | 26 | 2 | 69c18c44b33084ea |
| stored | 214.3 (read 0.2, link 45.3, emit 168.8) | 754.3 | 527.3 | 0 | 1 | 69c18c44b33084ea |

The bake took 1299.8 ms, saturated 21 times and wrote 1,697,624 bytes. The
stored process searched nothing and drew the same pixels as the one-program
compile. As on the sphere, those differ from the live scene path's pixels,
which is still not explained. The tables above were not regenerated.
