#!/usr/bin/env python3
"""Fixtures for baseline_ratchet.py: what counts as growth, and what as a move."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import baseline_ratchet as ratchet


def listed(*lines):
    return ratchet.entries("# header\n" + "".join(f"{line}\n" for line in lines))


class Grown(unittest.TestCase):
    def test_a_shrunk_or_equal_list_has_not_grown(self):
        base = listed("a.rs f like", "b.rs g like")
        self.assertEqual(ratchet.grown(base, base, " "), [])
        self.assertEqual(ratchet.grown(base, listed("a.rs f like"), " "), [])

    def test_a_new_entry_is_growth(self):
        base = listed("a.rs f like")
        self.assertEqual(ratchet.grown(base, listed("a.rs f like", "a.rs h like"), " "), ["a.rs h like"])

    def test_a_second_copy_of_a_listed_entry_is_growth(self):
        base = listed("a.rs f like")
        self.assertEqual(ratchet.grown(base, listed("a.rs f like", "a.rs f like"), " "), ["a.rs f like"])

    def test_a_move_keeps_its_entry_under_the_renamed_path(self):
        base = listed("a.rs f like")
        renamed = frozenset({("a.rs", "b.rs")})
        self.assertEqual(ratchet.grown(base, listed("b.rs f like"), " ", renamed), [])

    def test_the_same_text_in_a_file_that_was_not_renamed_is_growth(self):
        base = listed("a.rs f like")
        self.assertEqual(ratchet.grown(base, listed("b.rs f like"), " "), ["b.rs f like"])

    def test_one_removal_pays_for_one_move_only(self):
        base = listed("a.rs f like")
        now = listed("b.rs f like", "c.rs f like")
        renamed = frozenset({("a.rs", "b.rs"), ("a.rs", "c.rs")})
        self.assertEqual(ratchet.grown(base, now, " ", renamed), ["c.rs f like"])

    def test_swapping_one_violation_for_another_is_growth(self):
        base = listed("a.rs f like")
        self.assertEqual(ratchet.grown(base, listed("a.rs g arguments"), " "), ["a.rs g arguments"])

    def test_the_separator_decides_where_the_path_ends(self):
        base = listed("a.rs\t#[cfg(unix)]\tfn f() {")
        renamed = frozenset({("a.rs", "b.rs")})
        self.assertEqual(ratchet.grown(base, listed("b.rs\t#[cfg(unix)]\tfn f() {"), "\t", renamed), [])


class AgainstGit(unittest.TestCase):
    # A pre-commit run exports these to point git at its index snapshot. Left
    # set, the `git init` and `git commit` below would land in the real repo.
    INHERITED = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", ratchet.BASE_ENV)

    def setUp(self):
        self._saved = {name: os.environ.pop(name) for name in self.INHERITED if name in os.environ}
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        self.baseline = self.root / "baseline.txt"
        self.git("init", "-q")
        self.baseline.write_text("a.rs f like\n", encoding="utf-8")
        self.git("add", ".")
        self.git("commit", "-q", "-m", "base")
        os.environ[ratchet.BASE_ENV] = "HEAD"

    def tearDown(self):
        os.environ.pop(ratchet.BASE_ENV, None)
        os.environ.update(self._saved)
        self._tmp.cleanup()

    def git(self, *args):
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
        subprocess.run(["git", *identity, *args], cwd=self.root, check=True, capture_output=True)

    def test_the_working_tree_is_compared_with_the_base_commit(self):
        self.assertEqual(ratchet.report_growth(self.root, self.baseline, " "), 0)
        self.baseline.write_text("a.rs f like\na.rs g like\n", encoding="utf-8")
        self.assertEqual(ratchet.report_growth(self.root, self.baseline, " "), 1)

    def test_a_baseline_the_base_does_not_have_is_an_introduction(self):
        fresh = self.root / "fresh.txt"
        fresh.write_text("a.rs f like\n", encoding="utf-8")
        self.assertEqual(ratchet.report_growth(self.root, fresh, " "), 0)

    def pin_base(self):
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.root, check=True, capture_output=True, text=True)
        os.environ[ratchet.BASE_ENV] = head.stdout.strip()

    def commit_all(self, subject):
        self.git("add", ".")
        self.git("commit", "-q", "-m", subject)

    def test_a_revert_may_restore_entries(self):
        self.baseline.write_text("a.rs f like\na.rs g like\na.rs h like\n", encoding="utf-8")
        self.commit_all("before g and h were paid down")
        self.baseline.write_text("a.rs f like\n", encoding="utf-8")
        self.commit_all("refactor: pay down g and h")
        self.pin_base()
        self.baseline.write_text("a.rs f like\na.rs g like\n", encoding="utf-8")
        self.commit_all('Revert "refactor: pay down g"')
        self.assertEqual(ratchet.report_growth(self.root, self.baseline, " "), 0)
        self.baseline.write_text("a.rs f like\n", encoding="utf-8")
        self.commit_all("revert: put f back")
        self.baseline.write_text("a.rs f like\na.rs h like\n", encoding="utf-8")
        self.commit_all("revert(search): restore h")
        self.assertEqual(ratchet.report_growth(self.root, self.baseline, " "), 0)

    def test_a_revert_may_not_add_an_entry_the_baseline_never_held(self):
        self.pin_base()
        self.baseline.write_text("a.rs f like\na.rs new like\n", encoding="utf-8")
        self.commit_all("revert(search): anything at all")
        self.assertEqual(ratchet.report_growth(self.root, self.baseline, " "), 1)

    def test_a_change_that_is_not_only_reverts_may_not_grow(self):
        self.pin_base()
        self.baseline.write_text("a.rs f like\na.rs g like\n", encoding="utf-8")
        self.commit_all('Revert "refactor: pay down g"')
        (self.root / "other.txt").write_text("x\n", encoding="utf-8")
        self.commit_all("feat: something else")
        self.assertEqual(ratchet.report_growth(self.root, self.baseline, " "), 1)

    def test_a_renamed_file_keeps_its_entries(self):
        source = self.root / "a.rs"
        source.write_text("fn f(like) {}\n" * 3, encoding="utf-8")
        self.commit_all("base with source")
        self.pin_base()
        self.git("mv", "a.rs", "b.rs")
        self.baseline.write_text("b.rs f like\n", encoding="utf-8")
        self.assertEqual(ratchet.report_growth(self.root, self.baseline, " "), 0)

    def test_an_unresolvable_base_fails(self):
        os.environ[ratchet.BASE_ENV] = "no-such-ref"
        with self.assertRaises(ratchet.RatchetError):
            ratchet.merge_base(self.root)
        self.assertEqual(ratchet.report_growth(self.root, self.baseline, " "), 1)


if __name__ == "__main__":
    unittest.main(buffer=True)
