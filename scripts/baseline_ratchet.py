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
some entry with the same `<rest>` left the list in the same change.

The base is the merge base of HEAD and `$CHARTER_BASE`, or of HEAD and
`origin/main` when that is unset. A base that cannot be resolved is a failure,
never a skipped check.
"""
import os
import subprocess
from collections import Counter

BASE_ENV = "CHARTER_BASE"
DEFAULT_BASE = "origin/main"


class RatchetError(Exception):
    """The base to compare against could not be read."""


def entries(text):
    """The entries of one baseline file, with how many times each is listed."""
    return Counter(line for line in text.splitlines() if line and not line.startswith("#"))


def grown(base, now, separator):
    """Entries in `now` that `base` did not hold and that are not moves."""
    left = Counter(rest_of(key, separator) for key in (base - now).elements())
    new = []
    for key in sorted((now - base).elements()):
        rest = rest_of(key, separator)
        if left[rest] > 0:
            left[rest] -= 1
            continue
        new.append(key)
    return new


def rest_of(key, separator):
    """An entry without its path: what a move keeps."""
    _, found, rest = key.partition(separator)
    return rest if found else key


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
    except RatchetError as error:
        print(f"FAIL [base] {error}")
        return 1
    if base is None:
        print(f"note: {relative_path} is not in {commit[:9]}; this change introduces it")
        return 0
    new = grown(base, entries(baseline_path.read_text(encoding="utf-8")), separator)
    for key in new:
        print(f"FAIL [grown] {key}")
    if new:
        print(
            f"\n{relative_path} holds {len(new)} entr{'y' if len(new) == 1 else 'ies'} that "
            f"{commit[:9]} (the merge base) does not. The baseline only shrinks: fix the "
            f"code instead of listing it."
        )
    return len(new)
