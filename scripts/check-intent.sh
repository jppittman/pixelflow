#!/usr/bin/env bash
# Exercise the checker on isolated fixtures before checking the workspace.
# See docs/process/2026-10-15-intent-lives-with-the-module.md.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python3 -B scripts/test_check_intent.py
exec python3 -B scripts/check_intent.py
