#!/usr/bin/env bash
# Every doc link in `pixelflow` resolves, private items included. See
# check_rustdoc_links.py's module docstring for the rule and the baseline.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python3 -B scripts/test_baseline_ratchet.py
python3 -B scripts/test_check_rustdoc_links.py
exec python3 -B scripts/check_rustdoc_links.py "$@"
