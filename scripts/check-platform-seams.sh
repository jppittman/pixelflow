#!/usr/bin/env bash
# A platform cfg lives in one of the three seams AGENTS.md names ("Platform
# boundary"), or on a shrink-only allow-list. See check_platform_seams.py's
# module docstring for the rule and the list.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python3 -B scripts/test_baseline_ratchet.py
python3 -B scripts/test_check_platform_seams.py
exec python3 -B scripts/check_platform_seams.py "$@"
