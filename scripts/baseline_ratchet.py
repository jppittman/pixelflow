#!/usr/bin/env python3
"""A baseline that only shrinks.

A baseline lists what broke a rule before the rule had a check. It is a debt
ledger, and it is worth something only while two things hold:

  no dead entry   every line still matches something in the tree. A line that
                  matches nothing pre-approves the next violation of the same
                  spelling. The check that owns the baseline finds these: it
                  is the only one that knows what the tree holds now.
  no growth       the list holds nothing its version on the base branch did
                  not. Without this, "the baseline only shrinks" is a comment:
                  a hand-added line passes the check it sits beside.

This module is the second half, shared by every check that keeps a baseline.
An entry is `<path><separator><rest>`. A new entry is allowed only as a move:
an entry with the same `<rest>` left the list in the same change, under a path
git reports as renamed to the new one. Same text alone is not a move: the
lines are generic (`#[cfg(target_arch = "x86_64")]`), so a removal in one file
would otherwise pay for a new violation in another.

A revert is exempt. Reverting a change that paid a baseline down puts its
lines back, and the automatic-revert workflow opens that revert as a pull
request, so a ratchet that refused it would block the revert. When every
commit since the merge base is a revert, a line the baseline held at some
earlier commit is reported and not failed. A line it never held still fails:
a commit's title is not evidence that it restores anything.

The base is the merge base of HEAD and `$CHARTER_BASE`, or of HEAD and
`origin/main` when that is unset. A base that cannot be resolved is a failure,
never a skipped check.
"""
import os
import re
import subprocess
from collections import Counter, defaultdict

BASE_ENV = "CHARTER_BASE"
DEFAULT_BASE = "origin/main"


class RatchetError(Exception):
    """The base to compare against could not be read."""


def entries(text):
    """The entries of one baseline file, with how many times each is listed."""
    return Counter(line for line in text.splitlines() if line and not line.startswith("#"))


REVERT_SUBJECT = re.compile(r'^(Revert "|revert(\([^)]*\))?!?:)')


def grown(base, now, separator, renames=frozenset()):
    """Entries in `now` that `base` did not hold and that are not moves.

    `renames` holds `(old path, new path)` pairs git reported for the change;
    an entry may move only along one of them.
    """
    left = defaultdict(list)
    for key in (base - now).elements():
        path, rest = split(key, separator)
        left[rest].append(path)
    new = []
    for key in sorted((now - base).elements()):
        path, rest = split(key, separator)
        origin = next((old for old in left[rest] if (old, path) in renames), None)
        if origin is not None:
            left[rest].remove(origin)
            continue
        new.append(key)
    return new


def split(key, separator):
    """An entry's path, and the rest of it: what a move keeps."""
    path, found, rest = key.partition(separator)
    return (path, rest) if found else ("", key)


def renames_since(root, commit):
    """The `(old, new)` path pairs git reports as renamed from `commit` to the tree."""
    found = git(root, "diff", "--name-status", "-M", commit, "--")
    if found.returncode != 0:
        raise RatchetError(f"cannot list renames since {commit}: {found.stderr.strip()}")
    pairs = set()
    for line in found.stdout.splitlines():
        fields = line.split("\t")
        if fields[0].startswith("R") and len(fields) == 3:
            pairs.add((fields[1], fields[2]))
    return frozenset(pairs)


def is_revert(root, commit):
    """Whether every commit from `commit` to HEAD reverts an earlier one."""
    found = git(root, "log", "--no-merges", "--format=%s", f"{commit}..HEAD")
    if found.returncode != 0:
        raise RatchetError(f"cannot read the commits since {commit}: {found.stderr.strip()}")
    subjects = found.stdout.splitlines()
    return bool(subjects) and all(REVERT_SUBJECT.match(subject) for subject in subjects)


def removed_before(root, commit, relative_path):
    """Every line that left the baseline at or before `commit`."""
    found = git(root, "log", "--format=", "--unified=0", "-p", commit, "--", relative_path)
    if found.returncode != 0:
        raise RatchetError(f"cannot read the history of {relative_path}: {found.stderr.strip()}")
    return frozenset(line[1:] for line in found.stdout.splitlines() if line.startswith("-"))


def git(root, *args):
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)


def merge_base(root):
    """The commit the baseline may not grow against."""
    ref = os.environ.get(BASE_ENV) or DEFAULT_BASE
    found = git(root, "merge-base", ref, "HEAD")
    if found.returncode != 0:
        raise RatchetError(
            f"cannot find the merge base of `{ref}` and HEAD, so whether the baseline grew "
            f"is unknown: {found.stderr.strip() or 'git merge-base failed'}.\n"
            f"Fetch the base (`git fetch origin main`, with full history), or name it: "
            f"{BASE_ENV}=<ref>."
        )
    return found.stdout.strip()


def entries_at(root, commit, relative_path):
    """The baseline's entries at `commit`, or None if the file is not there."""
    listed = git(root, "ls-tree", "--name-only", commit, "--", relative_path)
    if listed.returncode != 0:
        raise RatchetError(f"cannot list {relative_path} at {commit}: {listed.stderr.strip()}")
    if not listed.stdout.strip():
        return None
    shown = git(root, "show", f"{commit}:{relative_path}")
    if shown.returncode != 0:
        raise RatchetError(f"cannot read {relative_path} at {commit}: {shown.stderr.strip()}")
    return entries(shown.stdout)


def report_growth(root, baseline_path, separator):
    """Print each entry the baseline gained since the merge base. Returns how many."""
    relative_path = str(baseline_path.relative_to(root))
    try:
        commit = merge_base(root)
        base = entries_at(root, commit, relative_path)
        if base is None:
            print(f"note: {relative_path} is not in {commit[:9]}; this change introduces it")
            return 0
        now = entries(baseline_path.read_text(encoding="utf-8"))
        new = grown(base, now, separator, renames_since(root, commit))
        restored = []
        if new and is_revert(root, commit):
            held = removed_before(root, commit, relative_path)
            restored = [key for key in new if key in held]
            new = [key for key in new if key not in held]
    except RatchetError as error:
        print(f"FAIL [base] {error}")
        return 1
    for key in restored:
        print(f"note [revert] {key}")
    if restored:
        print(f"\n{relative_path} regains {len(restored)} entries; every commit since {commit[:9]} is a revert.")
    for key in new:
        print(f"FAIL [grown] {key}")
    if new:
        print(
            f"\n{relative_path} holds {len(new)} entr{'y' if len(new) == 1 else 'ies'} that "
            f"{commit[:9]} (the merge base) does not. The baseline only shrinks: fix the "
            f"code instead of listing it."
        )
    return len(new)
