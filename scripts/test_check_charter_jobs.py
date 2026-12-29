#!/usr/bin/env python3
"""Fixtures for check_charter_jobs.py: how the aggregate is wired, and what passes."""
import contextlib
import io
import os
import unittest
from unittest import mock

import check_charter_jobs as check

WORKFLOW = """\
name: Presubmit
jobs:
  # A comment between jobs.
  change-scope:
    runs-on: ubuntu-latest
  intent:
    runs-on: ubuntu-latest
  fmt:
    needs: change-scope
  charter:
    name: Charter checks
    if: always()
    needs:
      - change-scope
      # why intent is here
      - intent
    runs-on: ubuntu-latest
"""


def wired(workflow=WORKFLOW):
    listed = {job: reason for job, reason in check.NOT_CHARTER.items() if job == "fmt"}
    saved, check.NOT_CHARTER = check.NOT_CHARTER, listed
    try:
        return check.structure_faults(workflow)
    finally:
        check.NOT_CHARTER = saved


def results(docs_only="false", **by_job):
    needs = {"change-scope": {"result": "success", "outputs": {"docs_only": docs_only}}}
    needs.update({job.replace("_", "-"): {"result": result, "outputs": {}} for job, result in by_job.items()})
    return needs


class Structure(unittest.TestCase):
    def test_every_job_is_needed_or_left_out_with_a_reason(self):
        self.assertEqual(wired(), ([], ["change-scope", "intent"]))

    def test_a_job_that_is_neither_fails(self):
        faults, _ = wired(WORKFLOW.replace("  fmt:", "  new-check:\n    runs-on: x\n  fmt:"))
        self.assertEqual(len(faults), 1)
        self.assertIn("`new-check` is neither needed", faults[0])

    def test_a_need_that_is_not_a_job_fails(self):
        faults, _ = wired(WORKFLOW.replace("      - intent", "      - intnet"))
        self.assertTrue(any("`intnet`, which is not a job" in fault for fault in faults))

    def test_the_aggregate_must_always_run(self):
        faults, _ = wired(WORKFLOW.replace("    if: always()\n", ""))
        self.assertTrue(any("if: always()" in fault for fault in faults))

    def test_a_workflow_without_the_aggregate_fails(self):
        faults, _ = wired(WORKFLOW.split("  charter:")[0])
        self.assertEqual(faults, ["no `charter` job in rust.yaml"])


class Results(unittest.TestCase):
    NEEDED = ["change-scope", "intent", "isa-matrix"]

    def test_all_success_passes(self):
        self.assertEqual(check.result_faults(results(intent="success", isa_matrix="success"), self.NEEDED), [])

    def test_failure_and_cancelled_fail(self):
        for bad in ("failure", "cancelled"):
            faults = check.result_faults(results(intent=bad, isa_matrix="success"), self.NEEDED)
            self.assertEqual(faults, [f"`intent` ended `{bad}`"])

    def test_a_skip_passes_only_on_a_docs_only_cl(self):
        skipped = dict(intent="success", isa_matrix="skipped")
        self.assertEqual(check.result_faults(results("true", **skipped), self.NEEDED), [])
        self.assertEqual(len(check.result_faults(results("false", **skipped), self.NEEDED)), 1)

    def test_a_failed_scope_job_leaves_no_skip_excused(self):
        needs = results(intent="success", isa_matrix="skipped")
        needs["change-scope"] = {"result": "failure", "outputs": {}}
        self.assertEqual(len(check.result_faults(needs, self.NEEDED)), 2)

    def test_a_needed_job_with_no_result_fails(self):
        faults = check.result_faults(results(intent="success"), self.NEEDED)
        self.assertEqual(faults, ["`isa-matrix` is in the workflow's `needs:` list but reported no result"])


class InCi(unittest.TestCase):
    def run_main(self, **env):
        with mock.patch.dict(os.environ, env, clear=False), contextlib.redirect_stdout(io.StringIO()):
            return check.main()

    def test_no_results_in_ci_fails(self):
        self.assertEqual(self.run_main(GITHUB_ACTIONS="true", NEEDS=""), 1)

    def test_no_results_outside_ci_reads_the_workflow_only(self):
        self.assertEqual(self.run_main(GITHUB_ACTIONS="", NEEDS=""), 0)


if __name__ == "__main__":
    unittest.main()
