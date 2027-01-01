#!/usr/bin/env bash
set -euo pipefail
exec "$1" --test "${@:2}"
