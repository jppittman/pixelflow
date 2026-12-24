#!/usr/bin/env bash
# Helper functions shared by .github/workflows/automatic-revert.yaml and
# scripts/test-automatic-revert.sh.

# Format a conventional-commit revert subject/PR title that satisfies
# scripts/check-cl-metadata.sh. Falls back to `revert: commit <sha7>` if the
# original subject is empty or whitespace-only.
format_revert_title() {
  local subject=$1
  local failing_sha=$2

  if [[ -z "${subject//[[:space:]]/}" ]]; then
    printf 'revert: commit %s\n' "${failing_sha:0:7}"
  else
    printf 'revert: %s\n' "$subject"
  fi
}

# Return 0 if a full commit message (`git log -1 --format=%B`) represents an
# automated or manual revert that must not be auto-reverted again.
is_revert_commit_message() {
  local commit_message=$1
  local subject=${commit_message%%$'\n'*}
  subject=${subject%$'\r'}

  local conventional_revert_re='^revert(\([[:alnum:]_.\/-]+\))?:[[:space:]]'
  local merge_revert_branch_re="^Merge (pull request #[0-9]+ from [^[:space:]]+/|(remote-tracking )?branch ['\"]?([^[:space:]'\"]*/)?)revert-failed-postsubmit-[0-9a-fA-F]{7,64}['\"]?([[:space:]]|$)"
  local trailer_re='^Automatic-Revert-Of:[[:space:]]*([0-9a-fA-F]{40}|[0-9a-fA-F]{64})[[:space:]]*$'

  local trailers
  trailers=$(printf '%s\n' "$commit_message" | git interpret-trailers --parse)
  if [[ -n "$trailers" ]] && grep -Eiq "$trailer_re" <<< "$trailers"; then
    return 0
  fi

  if [[ "$subject" =~ $merge_revert_branch_re ]]; then
    return 0
  fi

  if [[ "$subject" =~ $conventional_revert_re ]]; then
    return 0
  fi

  if [[ "$subject" == Revert\ \"* ]]; then
    return 0
  fi

  return 1
}

# Amend the revert commit created by `git revert --no-edit` to use the
# conventional revert title and append the `Automatic-Revert-Of:` trailer while
# preserving the generated revert body.
amend_revert_commit() {
  local revert_title=$1
  local failing_sha=$2
  local revert_body
  revert_body=$(git log -1 --format=%b HEAD)

  local amend_args=(-m "$revert_title")
  if [[ -n "${revert_body//[[:space:]]/}" ]]; then
    amend_args+=(-m "$revert_body")
  fi
  amend_args+=(-m "Automatic-Revert-Of: ${failing_sha}")

  git commit --amend "${amend_args[@]}"
}
