#!/usr/bin/env bash
# The `Charter checks` job needs every principle check, and they all passed.
# See check_charter_jobs.py's module docstring; with $NEEDS unset this reads
# only how the workflow is wired.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python3 -B scripts/test_check_charter_jobs.py
exec python3 -B scripts/check_charter_jobs.py
