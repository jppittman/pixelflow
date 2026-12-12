#!/usr/bin/env bash
#
# Every external `uses:` reference in `.github/workflows/*.{yml,yaml}` must pin
# to an immutable 40-character hexadecimal commit SHA.
#
# Mutable tags (e.g. `@v4`) and floating branches (e.g. `@stable`) can be moved
# upstream without a pull request here, exposing CI jobs -- including privileged
# workflows -- to supply-chain compromise. Local reusable workflow and action
# references (`./...`) resolve within the same commit and are exempt.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

declare -a workflow_files=()
if [[ $# -gt 0 ]]; then
  workflow_files=("$@")
else
  while IFS= read -r wf; do
    workflow_files+=("$wf")
  done < <(find "$repo_root/.github/workflows" -maxdepth 1 \( -name '*.yml' -o -name '*.yaml' \) -type f | sort)
fi

if [[ ${#workflow_files[@]} -eq 0 ]]; then
  echo "FAIL: no workflow files found to check" >&2
  exit 1
fi

fail=0
checked=0
exempt=0

for wf in "${workflow_files[@]}"; do
  rel="${wf#"$repo_root"/}"
  lineno=0
  while IFS= read -r line || [[ -n "$line" ]]; do
    lineno=$((lineno + 1))

    # Match YAML `uses:` or `- uses:` keys, skipping comment lines.
    if [[ "$line" =~ ^[[:space:]]*(-\ )?[[:space:]]*uses:[[:space:]]*(.+)$ ]]; then
      raw="${BASH_REMATCH[2]}"
      # Strip inline comment, trailing whitespace, and surrounding quotes.
      ref="${raw%%#*}"
      ref="${ref#"${ref%%[![:space:]]*}"}"
      ref="${ref%"${ref##*[![:space:]]}"}"
      ref="${ref#\'}"
      ref="${ref%\'}"
      ref="${ref#\"}"
      ref="${ref%\"}"

      # Local reusable workflows and local actions resolve within this commit.
      if [[ "$ref" == ./* ]]; then
        exempt=$((exempt + 1))
        continue
      fi

      checked=$((checked + 1))

      if [[ ! "$ref" =~ @[0-9a-f]{40}$ ]]; then
        echo "FAIL: ${rel}:${lineno}: unpinned action reference: ${ref}" >&2
        echo "      Pin to a 40-character commit SHA with a trailing version comment, e.g.:" >&2
        echo "        uses: owner/action@<40-char-sha> # ratchet:owner/action@vX" >&2
        fail=1
      fi
    fi
  done < "$wf"
done

if [[ "$fail" -eq 0 ]]; then
  echo "OK: all ${checked} external action references across ${#workflow_files[@]} workflow(s) are pinned to 40-character SHAs (${exempt} local reference(s) exempt)"
fi

exit "$fail"
