#!/usr/bin/env bash
#
# Every non-local GitHub Action `uses:` reference in `.github/workflows/` must
# be pinned to an immutable 40-character hexadecimal commit SHA rather than a
# mutable tag or branch.
#
# The scanner's own self-test runs first, so a scanner that has stopped
# flagging fails the job by itself.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

python3 scripts/check_actions_pinned.py --self-test
python3 scripts/check_actions_pinned.py
