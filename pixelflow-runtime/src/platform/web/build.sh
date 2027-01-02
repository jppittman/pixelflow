#!/usr/bin/env bash
# Run from the workspace root. The paired examples share an application name.
set -euo pipefail
source "$(dirname "$0")/target.sh"
package=${1:?expected package}
app=${2:?expected example}
out="target.noindex/$app-web"
build="$PWD/target.noindex/$app-build"
cargo run --release -p "$package" --example "$app" -- --web "$build"
PIXELFLOW_BUILD="$build" cargo rustc --release --target "$target" -p "$package" --example "$app-web" -- "${reactor_flags[@]}"
mkdir -p "$out"
wasm="target.noindex/$target/release/examples/$app-web.wasm"
cp "$wasm" "$out/play.wasm"
bytes=$(wc -c <"$wasm")
printf '{"extent":[960,540],"tablePages":0,"imagePages":%s,"imageBytes":%d}\n' "$(( (bytes + 65535) / 65536 ))" "$bytes" >"$out/layout.json"
cp pixelflow-runtime/src/platform/web/*.js "$out/"
