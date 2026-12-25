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
bazel build "${shared[@]}" //:pixelflow_codegen
bazel test "${shared[@]}" //:jit_cache_sharing
bazel build "${shared[@]}" --config=dist //:pfbench
out=$(mktemp -d)
bazel-bin/pfbench "$out/sample"
```

The codegen target builds `//:pixelflow_ir` and `//:pixelflow_search` as
dependencies. The benchmark prints nanoseconds per plane draw, JIT compile
and IR construction, then writes generated code and pixels to `sample.jit`
and `sample.pixels`. Use the dist profile for the benchmark only. It enables
fat LTO, one codegen unit, panic abort and symbol stripping.

## Runtime and browser applications

Build the runtime with `bazel build -c opt //:pixelflow_runtime`. The graph
includes the scheduler, compiler and SVG procedural macros, graphics with
SVG and serde, and audio. Linux hosts need pkg-config and X11/Xext development
libraries. Use Cargo for workspace-wide checks and features outside this graph.

[The dependency extension](bazel/crates.bzl) declares crate versions,
checksums, editions, features and edges explicitly. Keep those pins aligned
with the manifests and the application lock when upgrading. Registry sources
come through Bazel's downloader. The rules_rust build script runner executes
upstream Rust build scripts and the runtime's driver selection. Neither
dependency resolution nor compilation calls Cargo.

### Consuming PixelFlow

Declare `bazel_dep(name = "pixelflow")` and resolve the source at the root
with `local_path_override(module_name = "pixelflow", path = "../pixelflow")`
or an immutable Git override. Use `@pixelflow//:pixelflow_runtime` or the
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

[The web macro](bazel/app.bzl) takes an application cdylib entry point,
a native exporter accepting `--export-audio PATH`, page assets and the game
crate's Rust inputs. The exporter runs in the execution configuration.
The cdylib receives PIXELFLOW_BUILD as the audio directory. PixelFlow
links the stack pointer export and stages a flat web_dist containing the
page, matching JavaScript runtime, layout, license and compressed Wasm.
The package action uses Bash, gzip, awk and wc. Publishing and HTTP policy
belong to the consumer.

### Platform initialization

To set an explicit total memory ceiling, pass a startup message to
`pixelflow_web`, for example `platform_init = {"setMemoryLimit": {"bytes": 2147483648}}`.
The rule links the Wasm import with that maximum and carries the same message
in layout.json. The host consumes it before allocating shared linear memory.
Use whole 64 KiB pages, large enough for the initial image and runtime.
Omitting the message preserves the existing growth allowance.
A custom host can send `platformInit` via openRuntime within the linked maximum.

Native applications call `pixelflow_runtime::platform::send_init(PlatformInit::SetMemoryLimit { bytes })?`
before engine startup with a nonzero byte count. Linux lowers the process soft
address-space limit (page aligned). macOS rejects the request as unsupported.
The first accepted message closes the port. Engine startup also closes it.
