#!/usr/bin/env bash
#
# Configure this clone to use the repository's native .githooks/ directory and
# verify that the tools required by those hooks are available on PATH.
#
# Idempotent: safe to re-run at any time.
set -euo pipefail

repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"

git config core.hooksPath .githooks
echo "Configured git core.hooksPath = .githooks"

missing=0

check_tool() {
  local tool=$1
  local purpose=$2
  local hint=$3

  if command -v "$tool" >/dev/null 2>&1; then
    echo "OK: $tool ($(command -v "$tool"))"
  else
    echo "ERROR: missing required tool '$tool' ($purpose)" >&2
    echo "       $hint" >&2
    missing=1
  fi
}

check_tool "cargo" \
  "runs workspace formatting checks in pre-commit" \
  "Install the Rust toolchain via rustup (https://rustup.rs) matching rust-toolchain.toml."

check_tool "rustfmt" \
  "checks Rust formatting via 'cargo fmt --all -- --check'" \
  "Install with: rustup component add rustfmt"

check_tool "python3" \
  "runs static guardrail scripts (cfg encapsulation, intent, emit boundary)" \
  "Install Python 3 from your system package manager or https://www.python.org."

check_tool "git-lfs" \
  "required by .githooks/pre-push, post-commit, post-checkout, and post-merge" \
  "Install Git LFS (https://git-lfs.com), e.g. 'brew install git-lfs' or 'apt install git-lfs'."

if [[ "$missing" -ne 0 ]]; then
  echo "" >&2
  echo "core.hooksPath is set to .githooks, but one or more required tools are missing." >&2
  echo "Install the missing tool(s) above so git hooks can run cleanly." >&2
  exit 1
fi

echo "All git hook prerequisites are available."
