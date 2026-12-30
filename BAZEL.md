# Building PixelFlow with Bazel

Use Bazelisk as `bazel` from the repository root. It reads the pinned Bazel
version from `.bazelversion`. Bzlmod provisions Rust and the crate sources.
The first build needs network access and a native C/C++ toolchain.

Direct Cargo builds with separate target directories can recompile local
crates in every worktree. To reuse Bazel actions and extracted dependencies,
point each worktree at the same private, absolute cache directories. For
example, in Bash or Zsh run

```bash
cache="$HOME/.cache/pixelflow"
mkdir -p "$cache/actions" "$cache/repos"
shared=(--disk_cache="$cache/actions" --repo_contents_cache="$cache/repos")
bazel build "${shared[@]}" //pixelflow-codegen:pixelflow_codegen
bazel test "${shared[@]}" //pixelflow-codegen:jit_cache_sharing
bazel build "${shared[@]}" --config=dist //:pfbench
out=$(mktemp -d)
bazel-bin/pfbench "$out/sample"
```

The codegen target builds `//pixelflow-ir:pixelflow_ir` and `//pixelflow-search:pixelflow_search` as
dependencies. The benchmark prints nanoseconds per plane draw, JIT compile
and IR construction, then writes generated code and pixels to `sample.jit`
and `sample.pixels`. Use the dist profile for the benchmark only. It enables
fat LTO, one codegen unit, panic abort and symbol stripping.

## Runtime and browser applications

Build the runtime with `bazel build -c opt //pixelflow-runtime:pixelflow_runtime`. The graph
includes the scheduler, compiler and SVG procedural macros, graphics with
SVG and serde, and audio. Linux hosts need pkg-config and X11/Xext development
libraries. Use Cargo for workspace-wide checks and features outside this graph.

[The root module](MODULE.bazel) uses rules_rust crate_universe to resolve
Rust dependencies from the Cargo manifests and lockfile. Bazel can run
Cargo during dependency resolution. The per-crate BUILD files declare
the libraries, platform configuration and test targets.

### Consuming PixelFlow

Declare `bazel_dep(name = "pixelflow")` and resolve the source at the root
with `local_path_override(module_name = "pixelflow", path = "../pixelflow")`
or an immutable Git override. Use `@pixelflow//pixelflow-runtime:pixelflow_runtime` or the
individual libraries as Rust dependencies. Use compiler and SVG macros in
`proc_macro_deps`. The browser scripts are available as
`@pixelflow//:web_runtime`.

For threaded WASI, the root module must register the Rust toolchain from
MODULE.bazel including the extra target triple. Copy bazel/wasi.patch
to the same path in the root and include the rules_rust override. Bazel
only accepts patches in the main repository. With rules_rust 0.76.2 the
triple parser otherwise treats threads as the operating system. Keep the
threaded triple separate from plain wasip1 because their platform constraints
overlap. Validate a rules_rust upgrade before dropping the patch.

### Native and web applications

Load `pixelflow_application` from [app.bzl](bazel/app.bzl). The macro
takes the Rust crate inputs, a native target name, a web target name, page
files and the initial extent. List every reusable program once. Both
executables depend on that list. For example, these attributes select a
clocked scene, a filter, a picker and a soundtrack.

```starlark
    scenes = ["landmark", "shadow", "controls"],
    soundtrack = "music",
    assets = "art",
```

The application supplies a build entry under `feature = "export-scenes"`.
Call `scene_build::run` with a function receiving the entry name and its
output directory. Use `SceneField::export` for a picture, `scene_build::pixels`
for pixel-centered scalar passes, `scene_build::pointers` for input surfaces
and `AudioScene::export_library` for sound. The optional assets entry runs
once on the build host and writes target-independent data to a directory.
The application can read those files with
`include_bytes!(concat!(env!("PIXELFLOW_BUILD"), "/name"))`.

Under `feature = "linked-scenes"`, call `landmark::schedule(extent)`,
`shadow::link(&params, &inputs, asset)`, `controls::link(index, &surface)` and
`music::link(scene)`. Keep the resulting programs and rebind their inputs.
The rule builds code for the consuming target. Its WASI compiler runs under
the pinned Node toolchain and uses the memory import declared by that binary.

The web target stages a flat `web_dist` with the page, JavaScript runtime,
layout, license and compressed Wasm. The package action uses Bash, gzip,
awk and wc. Publishing and HTTP policy belong to the consumer.
To migrate from `pixelflow_web`, keep its target name in `web` and register
the soundtrack once alongside the other application programs.

### Linked scenes

Build the scene in an exporter binary. Put the artwork and its immutable
assets in that target's dependencies. The application depends on the
generated Rust library and needs no copy of the artwork constructor.

```starlark
load("@pixelflow//:bazel/scene.bzl", "pixelflow_scene")
load("@rules_rust//rust:defs.bzl", "rust_binary")

rust_binary(
    name = "export_landmark",
    srcs = ["export.rs"],
    deps = [
        ":art",
        "@pixelflow//pixelflow-core:pixelflow_core",
        "@pixelflow//pixelflow-graphics:pixelflow_graphics",
        "@pixelflow//:scene_build",
    ],
)

pixelflow_scene(name = "landmark", exporter = ":export_landmark")
```

The exporter constructs the actual field, including compositing, with the
same sampling contract the live scene uses. The clock stays open.

```rust
use pixelflow_core::Uniform;
use pixelflow_graphics::render::scene::{SceneField, Viewport};
use scene_build::Geometry;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let clock = Uniform::new(0.);
    let color = art::landmark(clock);
    let field = SceneField { color: &color, params: [clock], sampling: None };
    scene_build::write(field, Geometry::Adaptive(Viewport::Pixels([960, 540])))
}
```

The Bazel adapter passes the output directory to `SceneField::export`.
The build checks the generated format and verifies both the manifest and
text checksums against the generated Rust source. Build all three together.
These checks catch mixed artifacts. Only use output from a trusted build.
The native linker validates compiled rows in a private registry. Linking a
library leaves the application’s other kernels and JIT cache untouched.

Add `:landmark` to the application dependencies. Call
`landmark::schedule([width, height])?` at setup and on resize. The generated
crate retains its library. Use `landmark::link()?` for an independent instance. For fields with open fold counts use
`schedule_with(extent, &[(slot, count)])`. Supply those same counts in
their original slots when binding each frame. Only the clock changes
between frames in this example.

For a family of scalar passes, give `scene_build::sample_library` one
`scene_build::Samples` per variant. Declare the output fields, ordered
parameters, ordered input tables and immutable assets at build time.
At playback, `variant(index).link(&params, &inputs, asset)` restores the
chosen variant. For a single variant use `link(&params, &inputs, asset)`.
The resolver maps a build-local key to an immutable table of the declared
shape. Keep the same argument order, defaults and asset contents on both
sides. Only the build needs the fields.

Retain the linked passes across frames. Each pass projects the tables it
reads with `pass.project_inputs(&frame)`. If the lattice compiler selects fold
factors, the build stores those producers with their residual. On rebinding,
each producer reuses its previous result when its own inputs match.
Open discrete inputs still require direct rows. To supply another pass,
use `Lattice::from_buffer(range, &mut samples).collapse(&bound_pass)`
to draw into a row-major vector. Pass it to `input.snapshot(Arc::new(samples))`.
The binding owns those samples while consumers use them.

For one known resolution use `Geometry::Fixed([960, 540])`. This captures
the ordinary scene compiler's result and rejects any other resolution.

Declare each program once in `pixelflow_application`.
The [example application](bazel/linked_scene_app.rs) calls
`pixelflow_runtime::application!(run)` once at crate scope. The platform
supplies the entry point and calls the same `fn run()` on both builds. Bazel
builds the scene for each consumer. No scene files need to be copied into
the page or loaded by application JavaScript. Treat the generated Rust,
tables and executable text as trusted outputs of one build.

Native builds use the local OS, architecture and CPU tier. Build locally
on the deployment tier. A mismatch fails before execution.

Bazel resolves Node.js through its execution toolchain. Web builds run the
target exporter with baseline SIMD and embed its modules and portable
surface shader in `play.wasm.gz`. The canvas driver links the surface on
first presentation. It uses the bound SIMD frame if the shader or device
is unavailable. Memory targets always use SIMD. The browser still compiles
modules and device pipelines. PixelFlow search and emission run at build time.

The shader and raster program share one copy of each captured table. To
honor an explicit CPU selection, call `raster_only()` on the scheduled program
before binding it. Scheduling the library again retains device support.

Run `bazel test -c opt //:linked_scene_test //:linked_scene_web_test` to
exercise the [same exporter](bazel/scene_export.rs) and
[playback assertions](bazel/linked_scene_test.rs) on both targets.
The web test loads the compressed distribution through the browser host,
starts the application with real WASI workers and verifies two animated frames.
A separate recording bridge checks GPU calls. Build the same application
as a native binary with `bazel build -c opt //:linked_scene_native`.

### Platform initialization

To set an explicit total memory ceiling, pass a startup message to
`pixelflow_application`, for example `platform_init = {"setMemoryLimit": {"bytes": 2147483648}}`.
The rule links the Wasm import with that maximum and carries the same message
in layout.json. The host consumes it before allocating shared linear memory.
Use whole 64 KiB pages, large enough for the initial image and runtime.
Omitting the message preserves the existing growth allowance.
A custom host can send `platformInit` via openRuntime within the linked maximum.

Native applications call `pixelflow_runtime::platform::send_init(PlatformInit::SetMemoryLimit { bytes })?`
before engine startup with a nonzero byte count. Linux lowers the process soft
address-space limit (page aligned). macOS rejects the request as unsupported.
The first accepted message closes the port. Engine startup also closes it.
