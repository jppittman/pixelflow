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
wasm="target.noindex/wasm32-wasip1-threads/release/examples/${app//-/_}_web.wasm"
cp "$wasm" "$out/play.wasm"
bytes=$(wc -c <"$wasm")
printf '{"extent":[960,540],"tablePages":0,"imagePages":%s,"imageBytes":%d}\n' "$(( (bytes + 65535) / 65536 ))" "$bytes" >"$out/layout.json"
cp pixelflow-runtime/src/platform/web/*.js "$out/"
