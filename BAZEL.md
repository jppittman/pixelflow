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

This initial graph covers default features on the native CPU path, tested
on Apple Silicon. Use Cargo for other tests, features, applications and
workspace checks. Keep crate versions, checksums, feature selections and
build scripts in MODULE.bazel aligned with Cargo.lock and the manifests.
Bazel runs upstream Rust build scripts without invoking Cargo for resolution.
