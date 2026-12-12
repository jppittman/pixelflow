#!/usr/bin/env bash
# Regression test for automatic-revert conventional metadata and loop guard.

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
check_metadata="${repo_root}/scripts/check-cl-metadata.sh"

# shellcheck source=scripts/automatic-revert-helpers.sh
source "${repo_root}/scripts/automatic-revert-helpers.sh"

fail() {
  echo "FAIL: $*" >&2
  exit 1
}

assert_eq() {
  local expected=$1
  local actual=$2
  local label=$3
  if [[ "$actual" != "$expected" ]]; then
    fail "${label}: expected '${expected}', got '${actual}'"
  fi
}

assert_is_revert() {
  local label=$1
  local msg=$2
  if ! is_revert_commit_message "$msg"; then
    fail "${label}: expected loop guard to match message"
  fi
}

assert_not_revert() {
  local label=$1
  local msg=$2
  if is_revert_commit_message "$msg"; then
    fail "${label}: expected loop guard NOT to match message"
  fi
}

tmp_repo=$(mktemp -d)
trap 'rm -rf "$tmp_repo"' EXIT

git -C "$tmp_repo" init -q -b main
git -C "$tmp_repo" config user.name "Test User"
git -C "$tmp_repo" config user.email "test@example.com"
git -C "$tmp_repo" config commit.gpgsign false

# 1. Standard commit revert: passes check-cl-metadata.sh and carries trailer.
printf 'base\n' > "${tmp_repo}/file.txt"
git -C "$tmp_repo" add file.txt
git -C "$tmp_repo" commit -q -m "feat(core): initial state"

printf 'broken\n' > "${tmp_repo}/file.txt"
git -C "$tmp_repo" add file.txt
git -C "$tmp_repo" commit -q -m "feat(core): introduce postsubmit failure"
failing_sha=$(git -C "$tmp_repo" rev-parse HEAD)
subject=$(git -C "$tmp_repo" log -1 --format=%s "$failing_sha")
revert_title=$(format_revert_title "$subject" "$failing_sha")

assert_eq "revert: feat(core): introduce postsubmit failure" "$revert_title" "standard revert title"

git -C "$tmp_repo" checkout -q -b "revert-failed-postsubmit-${failing_sha:0:7}"
git -C "$tmp_repo" revert --no-edit "$failing_sha" >/dev/null
(cd "$tmp_repo" && amend_revert_commit "$revert_title" "$failing_sha" >/dev/null)

(cd "$tmp_repo" && bash "$check_metadata" "$revert_title" "$failing_sha" HEAD >/dev/null) \
  || fail "check-cl-metadata.sh rejected standard revert commit"

amended_subject=$(git -C "$tmp_repo" log -1 --format=%s HEAD)
amended_body=$(git -C "$tmp_repo" log -1 --format=%b HEAD)
trailer_val=$(git -C "$tmp_repo" log -1 --format='%(trailers:key=Automatic-Revert-Of,valueonly)' HEAD | tr -d '[:space:]')

assert_eq "$revert_title" "$amended_subject" "amended commit subject"
assert_eq "$failing_sha" "$trailer_val" "Automatic-Revert-Of trailer"
if [[ "$amended_body" != *"This reverts commit ${failing_sha}."* ]]; then
  fail "amended body lost git revert body: ${amended_body}"
fi

# Verify the amended commit itself trips the loop guard.
amended_full=$(git -C "$tmp_repo" log -1 --format=%B HEAD)
assert_is_revert "amended revert commit" "$amended_full"

# 2. Empty / whitespace-only subject fallback: still passes check-cl-metadata.sh.
assert_eq "revert: commit ${failing_sha:0:7}" "$(format_revert_title "" "$failing_sha")" "empty subject fallback"
assert_eq "revert: commit ${failing_sha:0:7}" "$(format_revert_title "   	  " "$failing_sha")" "whitespace subject fallback"

fallback_title=$(format_revert_title "   " "$failing_sha")
(cd "$tmp_repo" && amend_revert_commit "$fallback_title" "$failing_sha" >/dev/null)
(cd "$tmp_repo" && bash "$check_metadata" "$fallback_title" "$failing_sha" HEAD >/dev/null) \
  || fail "check-cl-metadata.sh rejected fallback revert title"

# 3. Merge commit revert (-m 1): passes check-cl-metadata.sh.
git -C "$tmp_repo" checkout -q main
git -C "$tmp_repo" checkout -q -b feature-branch
printf 'from-branch\n' > "${tmp_repo}/branch.txt"
git -C "$tmp_repo" add branch.txt
git -C "$tmp_repo" commit -q -m "feat(ci): add branch file"
git -C "$tmp_repo" checkout -q main
git -C "$tmp_repo" merge --no-ff -q feature-branch -m "Merge pull request #42 from user/feature-branch"
merge_sha=$(git -C "$tmp_repo" rev-parse HEAD)
merge_subject=$(git -C "$tmp_repo" log -1 --format=%s "$merge_sha")
merge_revert_title=$(format_revert_title "$merge_subject" "$merge_sha")

git -C "$tmp_repo" checkout -q -b "revert-failed-postsubmit-${merge_sha:0:7}"
git -C "$tmp_repo" revert --no-edit -m 1 "$merge_sha" >/dev/null
(cd "$tmp_repo" && amend_revert_commit "$merge_revert_title" "$merge_sha" >/dev/null)
(cd "$tmp_repo" && bash "$check_metadata" "$merge_revert_title" "$merge_sha" HEAD >/dev/null) \
  || fail "check-cl-metadata.sh rejected merge-commit revert"

# 4. Loop guard positive cases (squash, rebase, merge-commit, trailer-only, legacy, manual).
assert_is_revert "squash-merged automated revert" "$(cat <<'EOF'
revert: feat(core): introduce postsubmit failure (#1504)

Reverting 0123456789abcdef0123456789abcdef01234567 due to postsubmit failure.

Automatic-Revert-Of: 0123456789abcdef0123456789abcdef01234567
EOF
)"

assert_is_revert "squash-merged revert with edited title but trailer intact" "$(cat <<'EOF'
chore(ci): back out broken change (#1504)

Automatic-Revert-Of: 0123456789abcdef0123456789abcdef01234567
EOF
)"

assert_is_revert "rebase-merged automated revert" "$(cat <<'EOF'
revert: feat(core): introduce postsubmit failure

This reverts commit 0123456789abcdef0123456789abcdef01234567.

Automatic-Revert-Of: 0123456789abcdef0123456789abcdef01234567
EOF
)"

assert_is_revert "merge-commit merge of revert branch" "$(cat <<'EOF'
Merge pull request #1504 from jppittman/revert-failed-postsubmit-0123456

revert: feat(core): introduce postsubmit failure
EOF
)"

assert_is_revert "merge-commit merge of revert branch with custom body" "$(cat <<'EOF'
Merge pull request #1504 from jppittman/revert-failed-postsubmit-0123456

Emergency backout
EOF
)"

assert_is_revert "legacy Revert subject (GitHub UI committer)" "$(cat <<'EOF'
Revert "feat(core): introduce postsubmit failure" (#1504)

This reverts commit 0123456789abcdef0123456789abcdef01234567.
EOF
)"

assert_is_revert "squash-merged revert with multiple trailers" "$(cat <<'EOF'
chore(ci): back out broken change (#1504)

Automatic-Revert-Of: 0123456789abcdef0123456789abcdef01234567
Co-authored-by: Test User <test@example.com>
EOF
)"

assert_is_revert "git merge of local revert branch" "Merge branch 'revert-failed-postsubmit-0123456' into main"
assert_is_revert "git merge of remote-tracking revert branch" "Merge remote-tracking branch 'origin/revert-failed-postsubmit-0123456'"

assert_is_revert "manual conventional revert without scope" "revert: undo broken change"
assert_is_revert "manual conventional revert with scope" "revert(pixelflow-ir/opt): undo broken change"
assert_is_revert "CRLF conventional revert subject" $'revert: undo broken change\r\n\r\nBody'

# 5. Loop guard negative cases (normal commits that must not be misclassified).
assert_not_revert "normal feat commit" "feat(core): add new kernel"
assert_not_revert "fix mentioning revert in subject" "fix(ci): update automatic revert workflow"
assert_not_revert "non-conventional revert_helper prefix" "revert_helper: do something"
assert_not_revert "missing space after revert:" "revert:no-space"
assert_not_revert "normal PR merge commit" "Merge pull request #1505 from jppittman/feat/add-kernel"
assert_not_revert "ordinary prose mentioning trailer and branch prefix" "$(cat <<'EOF'
ci(revert): document loop guard behavior

A normal commit that discusses Automatic-Revert-Of: 0123456789abcdef0123456789abcdef01234567
or revert-failed-postsubmit-0123456 anywhere in its body must still be eligible
for automatic recovery if it breaks postsubmit.
EOF
)"
assert_not_revert "trailer-like line in middle of body followed by prose" "$(cat <<'EOF'
docs(ci): explain automatic revert trailer

Automatic-Revert-Of: 0123456789abcdef0123456789abcdef01234567

The line above is an example in prose, not a commit trailer.
EOF
)"
assert_not_revert "Automatic-Revert-Of trailer with invalid SHA" "$(cat <<'EOF'
chore(ci): test invalid trailer value

Automatic-Revert-Of: not-a-valid-sha
EOF
)"
assert_not_revert "Automatic-Revert-Of trailer with truncated SHA" "$(cat <<'EOF'
chore(ci): test short trailer value

Automatic-Revert-Of: 0123456
EOF
)"
assert_not_revert "non-merge subject mentioning revert-failed-postsubmit branch" "fix(ci): handle revert-failed-postsubmit-0123456 branch cleanup"
assert_not_revert "normal PR merge commit mentioning both strings in body" "$(cat <<'EOF'
Merge pull request #1533 from jppittman/ci/narrow-revert-guard

Narrow Automatic-Revert-Of: and revert-failed-postsubmit- checks.
EOF
)"

echo "PASS: all automatic-revert metadata and loop-guard tests passed"
