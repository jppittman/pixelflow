#!/usr/bin/env bash
#
# Staged-aware fast pre-commit runner.
#
# Runs formatting and fast static CI checks matching .github/workflows/rust.yaml
# based on which paths are staged for commit, avoiding slow scans (such as
# scripts/check-doc-paths.sh) on pure Rust edits that cannot affect them.
#
# In default (staged/commit) mode, all triggered checks run against a temporary
# snapshot of the git index so unrelated unstaged working-tree edits cannot
# block a commit and unstaged fixes cannot mask bad staged changes.
# Pass --all for manual whole-working-tree checks.
#
# Usage:
#   bash scripts/check-pre-commit.sh         # check staged changes (index snapshot)
#   bash scripts/check-pre-commit.sh --all   # run all fast checks on the working tree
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

# Preserve relative GIT_INDEX_FILE (e.g. during `git commit --only <path>`)
# before changing directories into the repo root or temporary index snapshot.
if [[ -n "${GIT_INDEX_FILE:-}" && "${GIT_INDEX_FILE}" != /* ]]; then
  GIT_INDEX_FILE="$(cd "$(dirname "$GIT_INDEX_FILE")" && pwd)/$(basename "$GIT_INDEX_FILE")"
  export GIT_INDEX_FILE
fi

repo_root="$(git rev-parse --show-toplevel 2>/dev/null || (cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd))"
cd "$repo_root"

run_fmt=0
run_bin_declarations=0
run_driver_cfg_coverage=0
run_cfg_encapsulation=0
run_intent=0
run_emit_boundary=0
run_pixelflow_exports=0
run_doc_paths=0
run_author_docs=0
run_signatures=0
run_platform_seams=0
run_script_portability=0
run_charter_jobs=0

if [[ "$run_all" -eq 1 ]]; then
  run_fmt=1
  run_bin_declarations=1
  run_driver_cfg_coverage=1
  run_cfg_encapsulation=1
  run_intent=1
  run_emit_boundary=1
  run_pixelflow_exports=1
  run_doc_paths=1
  run_author_docs=1
  run_signatures=1
  run_platform_seams=1
  run_script_portability=1
  run_charter_jobs=1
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
      *.rs|scripts/check-cfg-encapsulation.sh|scripts/check_cfg_encapsulation.py|scripts/cfg_encapsulation_baseline.txt|scripts/baseline_ratchet.py|scripts/test_baseline_ratchet.py)
        run_cfg_encapsulation=1
        ;;
    esac

    case "$path" in
      *.rs|scripts/check-signatures.sh|scripts/check_signatures.py|scripts/test_check_signatures.py|scripts/signature_baseline.txt|scripts/baseline_ratchet.py|scripts/test_baseline_ratchet.py)
        run_signatures=1
        ;;
    esac

    # check_platform_seams.py reads the cfg with check_cfg_encapsulation.py's parser.
    case "$path" in
      *.rs|scripts/check-platform-seams.sh|scripts/check_platform_seams.py|scripts/test_check_platform_seams.py|scripts/platform_seam_allowlist.txt|scripts/check_cfg_encapsulation.py|scripts/baseline_ratchet.py|scripts/test_baseline_ratchet.py)
        run_platform_seams=1
        ;;
    esac

    case "$path" in
      scripts/*.sh|.githooks/*|scripts/bash4_constructs.txt)
        run_script_portability=1
        ;;
    esac

    case "$path" in
      .github/workflows/rust.yaml|scripts/check-charter-jobs.sh|scripts/check_charter_jobs.py|scripts/test_check_charter_jobs.py)
        run_charter_jobs=1
        ;;
    esac

    case "$path" in
      intent.md|*/intent.md|mod.rs|*/mod.rs|Cargo.toml|*/Cargo.toml|scripts/check-intent.sh|scripts/check_intent.py|scripts/test_check_intent.py)
        run_intent=1
        ;;
    esac

    case "$path" in
      pixelflow/src/codegen/*|scripts/check-emit-boundary.sh|scripts/check_emit_boundary.py)
        run_emit_boundary=1
        ;;
    esac

    case "$path" in
      pixelflow*/src/lib.rs|pixelflow/src/lattice/mod.rs|pixelflow/src/lattice/native_exports.rs|pixelflow-graphics/src/components/mod.rs|pixelflow-runtime/src/api/mod.rs|pixelflow-runtime/src/api/public.rs|scripts/check-pixelflow-exports.sh|scripts/check_pixelflow_exports.py|scripts/test_check_pixelflow_exports.py|scripts/pixelflow_exports_exceptions.txt|scripts/baseline_ratchet.py|scripts/test_baseline_ratchet.py)
        run_pixelflow_exports=1
        ;;
    esac

    case "$path" in
      docs/*|intent.md|*/intent.md|CLAUDE.md|AGENTS.md|GEMINI.md|scripts/check-doc-paths.sh|scripts/doc-paths-baseline.txt)
        run_doc_paths=1
        ;;
    esac

    # The documents an author learns from, and the sources whose public names
    # they cite: renaming an item is as able to break them as editing the prose.
    case "$path" in
      AGENTS.md|CLAUDE.md|GEMINI.md|docs/MODULES.md|pixelflow-graphics/README.md|.agents/skills/*|.claude/skills/*|scripts/check_author_docs.py|scripts/author_docs_baseline.txt|scripts/baseline_ratchet.py)
        run_author_docs=1
        ;;
      pixelflow-graphics/src/*.rs|pixelflow-core/src/*.rs|pixelflow-runtime/src/*.rs|pixelflow/src/*.rs|pixelflow-svg/src/*.rs)
        run_author_docs=1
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
        run_author_docs=1
        run_intent=1
        run_signatures=1
        # A deleted file takes its baseline and allow-list lines with it.
        run_cfg_encapsulation=1
        run_platform_seams=1
        ;;
      *.sh|*.py|*.json|*.md|*.yaml|*.yml|*.toml|*.txt)
        run_intent=1
        run_author_docs=1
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
      pixelflow/src/codegen/*)
        run_emit_boundary=1
        ;;
    esac
  done < <(git diff --cached --no-renames --name-only --diff-filter=D)

  if [[ "$has_staged" -eq 0 ]]; then
    echo "pre-commit: no staged files; skipping checks (pass --all to run all fast checks)."
    exit 0
  fi

  if [[ "$run_fmt" -eq 0 && "$run_bin_declarations" -eq 0 && "$run_driver_cfg_coverage" -eq 0 && \
        "$run_cfg_encapsulation" -eq 0 && "$run_intent" -eq 0 && "$run_emit_boundary" -eq 0 && \
        "$run_pixelflow_exports" -eq 0 && "$run_doc_paths" -eq 0 && "$run_author_docs" -eq 0 && \
        "$run_signatures" -eq 0 && "$run_platform_seams" -eq 0 && "$run_script_portability" -eq 0 && \
        "$run_charter_jobs" -eq 0 ]]; then
    echo "pre-commit: no fast checks triggered for staged files."
    exit 0
  fi

  # Materialize the git index snapshot so every check inspects exactly what is
  # staged for commit rather than the working tree. Disable LFS smudging so
  # large binary assets are not hydrated into the temporary directory.
  snapshot_dir="$(mktemp -d)"
  cleanup() {
    rm -rf "$snapshot_dir"
  }
  trap cleanup EXIT

  git_dir="$(git rev-parse --absolute-git-dir)"
  git -c filter.lfs.smudge= -c filter.lfs.process= -c filter.lfs.required=false \
    checkout-index --all --prefix="$snapshot_dir/"

  cd "$snapshot_dir"
  export GIT_DIR="$git_dir"
  export GIT_WORK_TREE="$snapshot_dir"
fi

if [[ "$run_fmt" -eq 1 ]]; then
  echo "pre-commit: running cargo fmt --all -- --check"
  cargo fmt --all -- --check
fi

if [[ "$run_bin_declarations" -eq 1 ]]; then
  echo "pre-commit: running scripts/check-bin-declarations.sh"
  bash scripts/check-bin-declarations.sh
fi

if [[ "$run_driver_cfg_coverage" -eq 1 ]]; then
  echo "pre-commit: running scripts/check-driver-cfg-coverage.sh"
  bash scripts/check-driver-cfg-coverage.sh
fi

if [[ "$run_cfg_encapsulation" -eq 1 ]]; then
  echo "pre-commit: running scripts/check-cfg-encapsulation.sh"
  bash scripts/check-cfg-encapsulation.sh
fi

if [[ "$run_intent" -eq 1 ]]; then
  echo "pre-commit: running scripts/check-intent.sh"
  bash scripts/check-intent.sh
fi

if [[ "$run_emit_boundary" -eq 1 ]]; then
  echo "pre-commit: running scripts/check-emit-boundary.sh"
  bash scripts/check-emit-boundary.sh
fi

if [[ "$run_pixelflow_exports" -eq 1 ]]; then
  echo "pre-commit: running scripts/check-pixelflow-exports.sh"
  bash scripts/check-pixelflow-exports.sh
fi

if [[ "$run_doc_paths" -eq 1 ]]; then
  echo "pre-commit: running scripts/check-doc-paths.sh"
  bash scripts/check-doc-paths.sh
fi

if [[ "$run_author_docs" -eq 1 ]]; then
  echo "pre-commit: running scripts/check_author_docs.py"
  python3 scripts/check_author_docs.py
fi

if [[ "$run_signatures" -eq 1 ]]; then
  echo "pre-commit: running scripts/check-signatures.sh"
  bash scripts/check-signatures.sh
fi

if [[ "$run_platform_seams" -eq 1 ]]; then
  echo "pre-commit: running scripts/check-platform-seams.sh"
  bash scripts/check-platform-seams.sh
fi

if [[ "$run_script_portability" -eq 1 ]]; then
  echo "pre-commit: running scripts/check-script-portability.sh"
  bash scripts/check-script-portability.sh
fi

if [[ "$run_charter_jobs" -eq 1 ]]; then
  echo "pre-commit: running scripts/check-charter-jobs.sh"
  # NEEDS is CI's: here only the workflow's wiring is read.
  env -u NEEDS bash scripts/check-charter-jobs.sh
fi
