#!/usr/bin/env bash
# Every shell script here runs under bash 3.2, the /bin/bash macOS ships.
#
# CI runs these scripts under bash 5 and a Mac runs them under 3.2, so a
# script that reaches for a bash 4 builtin is green in CI and dies on the
# machine the pre-commit hook runs on: `mapfile: command not found`, exit 127,
# from a check that has not looked at anything. CI cannot see that by running
# the script, so this reads the scripts for the constructs instead.
#
# What it cannot read: an empty array expanded under `set -u`, which bash 3.2
# calls unbound. Write `${a+"${a[@]}"}` when an array may be empty.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# One construct per line: its name, a tab, an extended regex. Kept out of this
# file so the table is not read as a script that uses what it lists.
constructs=scripts/bash4_constructs.txt
if ! grep -q '^[^#]' "$constructs"; then
  echo "$constructs is missing or lists nothing, so nothing would be checked" >&2
  exit 2
fi

scripts=()
while IFS= read -r path; do
  scripts+=("$path")
done < <(git ls-files 'scripts/*.sh' '.githooks/*')
if [[ ${#scripts[@]} -eq 0 ]]; then
  echo "no shell scripts found -- check the git ls-files patterns still match" >&2
  exit 2
fi

failed=0
for path in "${scripts[@]}"; do
  [[ -f "$path" ]] || continue
  if ! bash -n "$path"; then
    echo "FAIL [syntax] $path does not parse under bash ${BASH_VERSION}"
    failed=1
  fi
  while IFS=$'\t' read -r name pattern; do
    # Whole-line comments are prose; a script may name what it avoids.
    # grep exits 1 for no match and 2 for an error: only the first is clean.
    status=0
    matches="$(grep -nE -- "$pattern" "$path")" || status=$?
    if [[ $status -gt 1 ]]; then
      echo "FAIL [table] $constructs: pattern for $name does not run under grep -E: $pattern"
      failed=1
      continue
    fi
    found="$(printf '%s\n' "$matches" | grep -vE '^[0-9]+:[[:space:]]*#' || true)"
    [[ -n "$found" ]] || continue
    while IFS= read -r hit; do
      echo "FAIL [bash 4] $path:${hit%%:*}: $name: ${hit#*:}"
    done <<<"$found"
    failed=1
  done < <(grep -v '^#' "$constructs")
done

if [[ $failed -ne 0 ]]; then
  echo ""
  echo "macOS ships bash 3.2, and the pre-commit hook runs these scripts with it."
  echo "Use a \`while read\` loop for mapfile, a \`case\` for an associative array."
  exit 1
fi

echo "OK: ${#scripts[@]} shell scripts use nothing newer than bash 3.2 (checked under bash ${BASH_VERSION})"
