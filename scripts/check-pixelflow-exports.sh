#!/usr/bin/env bash
# Enforce `pixelflow`'s minimal public API surface and shrink-only exceptions.txt.
# See check_pixelflow_exports.py's module docstring for the rule and the list.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python3 -B scripts/test_baseline_ratchet.py
python3 -B scripts/test_check_pixelflow_exports.py
exec python3 -B scripts/check_pixelflow_exports.py "$@"
