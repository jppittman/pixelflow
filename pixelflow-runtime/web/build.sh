#!/usr/bin/env bash
# Run from the workspace root. The paired examples share an application name.
set -euo pipefail
package=${1:?expected package}
app=${2:?expected example}
out="target.noindex/$app-web"
build="$PWD/target.noindex/$app-build"
cargo run --release -p "$package" --example "$app" -- --web "$build"
PIXELFLOW_BUILD="$build" cargo rustc --release --target wasm32-wasip1-threads -p "$package" --example "$app-web" -- -C link-arg=--export=__stack_pointer
mkdir -p "$out"
cp "target.noindex/wasm32-wasip1-threads/release/examples/${app//-/_}_web.wasm" "$out/play.wasm"
shopt -s nullglob
cp "$build"/{layout.json,pixels.wasm,pixels.wgsl,rows.wasm} "$build"/audio_*.wasm "$out/"
cp actor-scheduler-web/{callback,shared,thread,wasi}.js pixelflow-runtime/web/*.js "$out/"
