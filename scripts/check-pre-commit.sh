#!/usr/bin/env bash
#
# Staged-aware fast pre-commit runner.
#
# Runs formatting and fast static CI checks matching .github/workflows/rust.yaml
# based on which paths are staged for commit, avoiding slow scans (such as
# scripts/check-doc-paths.sh) on pure Rust edits that cannot affect them.
#
# Usage:
#   bash scripts/check-pre-commit.sh         # check staged changes
#   bash scripts/check-pre-commit.sh --all   # run all fast checks unconditionally
set -euo pipefail

usage() {
  echo "usage: $0 [--all]" >&2
  exit 2
}

run_all=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --all)
      run_all=1
      shift
      ;;
    -h|--help)
      usage
      ;;
    *)
      echo "unknown argument: $1" >&2
      usage
      ;;
  esac
done

repo_root="$(git rev-parse --show-toplevel 2>/dev/null || (cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd))"
cd "$repo_root"

run_fmt=0
run_bin_declarations=0
run_driver_cfg_coverage=0
run_cfg_encapsulation=0
run_intent=0
run_emit_boundary=0
run_doc_paths=0

if [[ "$run_all" -eq 1 ]]; then
  run_fmt=1
  run_bin_declarations=1
  run_driver_cfg_coverage=1
  run_cfg_encapsulation=1
  run_intent=1
  run_emit_boundary=1
  run_doc_paths=1
else
  has_staged=0

  while IFS= read -r path; do
    [[ -n "$path" ]] || continue
    has_staged=1

    case "$path" in
      *.rs|Cargo.toml|*/Cargo.toml|rustfmt.toml|.rustfmt.toml)
        run_fmt=1
        ;;
    esac

    case "$path" in
      src/bin/*.rs|*/src/bin/*.rs|Cargo.toml|*/Cargo.toml|scripts/check-bin-declarations.sh)
        run_bin_declarations=1
        ;;
    esac

    case "$path" in
      build.rs|*/build.rs|scripts/check-driver-cfg-coverage.sh)
        run_driver_cfg_coverage=1
        ;;
    esac

    case "$path" in
      *.rs|scripts/check-cfg-encapsulation.sh|scripts/check_cfg_encapsulation.py|scripts/cfg_encapsulation_baseline.txt)
        run_cfg_encapsulation=1
        ;;
    esac

    case "$path" in
      intent.md|*/intent.md|mod.rs|*/mod.rs|Cargo.toml|*/Cargo.toml|scripts/check-intent.sh|scripts/check_intent.py)
        run_intent=1
        ;;
    esac

    case "$path" in
      pixelflow-codegen/src/*|scripts/check-emit-boundary.sh|scripts/check_emit_boundary.py)
        run_emit_boundary=1
        ;;
    esac

    case "$path" in
      docs/*|intent.md|*/intent.md|CLAUDE.md|AGENTS.md|GEMINI.md|scripts/check-doc-paths.sh|scripts/doc-paths-baseline.txt)
        run_doc_paths=1
        ;;
    esac
  done < <(git diff --cached --name-only --diff-filter=ACMR)

  # Deletions and renames (old path) can break path references in docs and
  # intent.md, or leave manifest declarations out of sync.
  while IFS= read -r path; do
    [[ -n "$path" ]] || continue
    has_staged=1

    case "$path" in
      *.rs)
        run_doc_paths=1
        run_intent=1
        ;;
      *.sh|*.py|*.json|*.md|*.yaml|*.yml|*.toml|*.txt)
        run_intent=1
        ;;
    esac

    case "$path" in
      src/bin/*.rs|*/src/bin/*.rs|Cargo.toml|*/Cargo.toml)
        run_bin_declarations=1
        ;;
    esac

    case "$path" in
      build.rs|*/build.rs)
        run_driver_cfg_coverage=1
        ;;
    esac

    case "$path" in
      pixelflow-codegen/src/*)
        run_emit_boundary=1
        ;;
    esac
  done < <(git diff --cached --no-renames --name-only --diff-filter=D)

  if [[ "$has_staged" -eq 0 ]]; then
    echo "pre-commit: no staged files; skipping checks (pass --all to run all fast checks)."
    exit 0
  fi
fi

ran=0

if [[ "$run_fmt" -eq 1 ]]; then
  echo "pre-commit: running cargo fmt --all -- --check"
  cargo fmt --all -- --check
  ran=$((ran + 1))
fi

if [[ "$run_bin_declarations" -eq 1 ]]; then
  echo "pre-commit: running scripts/check-bin-declarations.sh"
  bash scripts/check-bin-declarations.sh
  ran=$((ran + 1))
fi

if [[ "$run_driver_cfg_coverage" -eq 1 ]]; then
  echo "pre-commit: running scripts/check-driver-cfg-coverage.sh"
  bash scripts/check-driver-cfg-coverage.sh
  ran=$((ran + 1))
fi

if [[ "$run_cfg_encapsulation" -eq 1 ]]; then
  echo "pre-commit: running scripts/check-cfg-encapsulation.sh"
  bash scripts/check-cfg-encapsulation.sh
  ran=$((ran + 1))
fi

if [[ "$run_intent" -eq 1 ]]; then
  echo "pre-commit: running scripts/check-intent.sh"
  bash scripts/check-intent.sh
  ran=$((ran + 1))
fi

if [[ "$run_emit_boundary" -eq 1 ]]; then
  echo "pre-commit: running scripts/check-emit-boundary.sh"
  bash scripts/check-emit-boundary.sh
  ran=$((ran + 1))
fi

if [[ "$run_doc_paths" -eq 1 ]]; then
  echo "pre-commit: running scripts/check-doc-paths.sh"
  bash scripts/check-doc-paths.sh
  ran=$((ran + 1))
fi

if [[ "$ran" -eq 0 ]]; then
  echo "pre-commit: no fast checks triggered for staged files."
fi
