#!/usr/bin/env bash
# Stage the payload beside the browser host. The caller owns publication.
set -euo pipefail
wasm=${1:?WASI image}
out=${2:?output directory}
license=${3:?PixelFlow license}
width=${4:?width}
height=${5:?height}
bytes=$(wc -c <"$wasm")
gzip -nc "$wasm" >"$out/play.wasm.gz"
suffix=""
if [[ -n ${6:-} ]]; then suffix=',"platformInit":'"$6"; fi
printf '{"extent":[%s,%s],"tablePages":0,"imagePages":%s,"imageBytes":%d%s}\n' "$width" "$height" "$(( (bytes + 65535) / 65536 ))" "$bytes" "$suffix" >"$out/layout.json"
awk '{sub(/[[:space:]]+$/, ""); if (length) {while (blank>0) {print ""; blank--}; print} else blank++}' "$license" >"$out/pixelflow-license.txt"
