#!/usr/bin/env bash
# Build the static site. Pass a port to serve it locally.
set -euo pipefail
cd "$(dirname "$0")/.."
web=pixelflow-runtime/examples/foldlight/web
out=target.noindex/foldlight-web
bash pixelflow-runtime/src/platform/web/build.sh pixelflow-runtime foldlight
cp target.noindex/foldlight-build/room*.rgba "$web"/*.js "$web/index.html" "$out/"
if [[ $# -gt 0 ]]; then
    server="$PWD/pixelflow-runtime/src/platform/web/serve.py"
    cd "$out"
    exec python3 "$server" "$1"
fi
