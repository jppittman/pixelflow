#!/bin/bash
# Called on a fresh runner after an independent checkout of the trusted revision.
set -Eeuo pipefail
trap 'echo "Artifact verification failed at line $LINENO" >&2' ERR
test "$(git rev-parse HEAD)" = "$GITHUB_SHA"
[[ "$ARTIFACT" =~ ^[0-9]+$ ]]
endpoint="repos/$GITHUB_REPOSITORY/actions/artifacts/$ARTIFACT"
test "$(gh api "$endpoint" --jq '.workflow_run.id')" = "$GITHUB_RUN_ID"
test "$(gh api "$endpoint" --jq '.name')" = "macos-input-$GITHUB_RUN_ATTEMPT"
gh api "$endpoint/zip" > "$RUNNER_TEMP/input.zip"
unset GH_TOKEN
plutil -lint .github/core-term.plist
python3 -I .github/assemble_core_term.py
app="$RUNNER_TEMP/payload/CoreTerm.app/Contents"
plutil -lint "$app/Info.plist"
test -x "$app/MacOS/CoreTerm"
echo "$DIGEST  $app/MacOS/CoreTerm" | shasum -a 256 -c -
echo "Reconstructed CoreTerm at $GITHUB_SHA from artifact $ARTIFACT (SHA-256 $DIGEST)"
