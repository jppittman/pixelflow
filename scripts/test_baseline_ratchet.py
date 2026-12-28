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

    def test_a_move_keeps_its_entry_under_the_new_path(self):
        base = listed("a.rs f like")
        self.assertEqual(ratchet.grown(base, listed("b.rs f like"), " "), [])

    def test_one_removal_pays_for_one_move_only(self):
        base = listed("a.rs f like")
        now = listed("b.rs f like", "c.rs f like")
        self.assertEqual(ratchet.grown(base, now, " "), ["c.rs f like"])

    def test_swapping_one_violation_for_another_is_growth(self):
        base = listed("a.rs f like")
        self.assertEqual(ratchet.grown(base, listed("a.rs g arguments"), " "), ["a.rs g arguments"])

    def test_the_separator_decides_where_the_path_ends(self):
        base = listed("a.rs\t#[cfg(unix)]\tfn f() {")
        self.assertEqual(ratchet.grown(base, listed("b.rs\t#[cfg(unix)]\tfn f() {"), "\t"), [])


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

    def test_an_unresolvable_base_fails(self):
        os.environ[ratchet.BASE_ENV] = "no-such-ref"
        with self.assertRaises(ratchet.RatchetError):
            ratchet.merge_base(self.root)
        self.assertEqual(ratchet.report_growth(self.root, self.baseline, " "), 1)


if __name__ == "__main__":
    unittest.main(buffer=True)
