#!/usr/bin/env python3
"""Fixtures for check_rustdoc_links.py: what fails, what is ratcheted, what is noise."""
import json
import unittest
from collections import Counter

import check_rustdoc_links as check


def message(text, code=None, level="warning", file_name="pixelflow/src/ir/kernel.rs"):
    spans = [{"file_name": file_name, "is_primary": True}] if file_name else []
    return json.dumps({
        "reason": "compiler-message",
        "message": {
            "level": level,
            "message": text,
            "code": {"code": code} if code else None,
            "spans": spans,
            "rendered": f"{level}: {text}\n",
        },
    })


PRIVATE = message(
    "public documentation for `Kernel` links to private item `crate::ir::ExprArena`",
    check.PRIVATE_LINK,
)
ENTRY = "pixelflow/src/ir/kernel.rs\tKernel -> crate::ir::ExprArena"
BROKEN = message("unresolved link to `Gone`", "rustdoc::broken_intra_doc_links")


class Classify(unittest.TestCase):
    def test_a_private_link_is_an_entry_and_not_a_failure(self):
        self.assertEqual(check.classify([PRIVATE]), (Counter({ENTRY: 1}), []))

    def test_the_same_link_twice_is_two_occurrences(self):
        self.assertEqual(check.classify([PRIVATE, PRIVATE])[0], Counter({ENTRY: 2}))

    def test_every_other_lint_is_a_failure(self):
        for code in ("rustdoc::broken_intra_doc_links", "rustdoc::redundant_explicit_links",
                     "rustdoc::invalid_rust_codeblocks", "rustdoc::bare_urls", "unused_imports"):
            private, other = check.classify([message("x", code)])
            self.assertEqual((private, len(other)), (Counter(), 1), code)

    def test_an_error_without_a_lint_name_is_a_failure(self):
        self.assertEqual(len(check.classify([message("cannot find type", level="error")])[1]), 1)

    def test_summaries_notes_and_artifacts_are_not_diagnostics(self):
        quiet = [
            message("`pixelflow` (lib doc) generated 3 warnings", file_name=None),
            message("a note", level="note"),
            json.dumps({"reason": "compiler-artifact"}),
            json.dumps({"reason": "build-finished", "success": True}),
            "   Documenting pixelflow v0.1.0",
        ]
        self.assertEqual(check.classify(quiet), (Counter(), []))

    def test_a_private_link_in_an_unknown_shape_is_refused(self):
        reworded = message("public docs link somewhere private", check.PRIVATE_LINK)
        with self.assertRaises(check.UnreadableDiagnostic):
            check.classify([reworded])


class Judge(unittest.TestCase):
    def test_a_listed_private_link_passes(self):
        self.assertEqual(check.judge(Counter({ENTRY: 1}), [], Counter({ENTRY: 1})), [])

    def test_an_unlisted_private_link_is_new(self):
        failures = check.judge(Counter({ENTRY: 1}), [], Counter())
        self.assertEqual(len(failures), 1)
        self.assertTrue(failures[0].startswith("FAIL [new] pixelflow/src/ir/kernel.rs"))

    def test_a_second_occurrence_of_a_listed_link_is_new(self):
        self.assertEqual(len(check.judge(Counter({ENTRY: 2}), [], Counter({ENTRY: 1}))), 1)

    def test_a_listed_link_that_is_gone_must_leave_the_list(self):
        failures = check.judge(Counter(), [], Counter({ENTRY: 1}))
        self.assertEqual(len(failures), 1)
        self.assertTrue(failures[0].startswith("FAIL [fixed]"))

    def test_a_broken_link_fails_whatever_the_baseline_holds(self):
        _, other = check.classify([BROKEN])
        failures = check.judge(Counter(), other, Counter({ENTRY: 1}))
        self.assertEqual([f.split("]")[0] for f in failures], ["FAIL [rustdoc", "FAIL [fixed"])


if __name__ == "__main__":
    unittest.main()
