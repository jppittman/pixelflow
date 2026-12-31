#!/usr/bin/env bash
# Hold function signatures and doc examples to the style rules. See
# check_signatures.py's module docstring for the rules and the baseline.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python3 -B scripts/test_baseline_ratchet.py
python3 -B scripts/test_check_signatures.py
exec python3 -B scripts/check_signatures.py "$@"
