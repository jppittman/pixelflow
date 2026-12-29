#!/usr/bin/env python3
"""One verdict for every check that holds a written principle.

`Charter checks` is the aggregate job of .github/workflows/rust.yaml: it
`needs` each principle check and this script turns their results into one.
Branch protection can then require a single name, and a check added later is
required the day it lands instead of the day someone edits the ruleset.

Two things are read.

  the workflow   every job is either one the aggregate needs or one listed in
                 NOT_CHARTER with the reason it is left out. A new job that is
                 neither fails here, so a check cannot be added and forgotten.
                 This half needs no CI and runs before a commit.
  the results    `$NEEDS`, the `needs` context as JSON. Every job succeeded, or
                 was skipped on a CL that `change-scope` called docs-only (the
                 build jobs skip themselves there by a job-level `if`).
                 `failure` and `cancelled` fail; so does a skip on any other
                 CL, which is how a job reports that something it needed
                 failed.

With `$NEEDS` unset only the workflow is read, and the output says so. In
GitHub Actions (`$GITHUB_ACTIONS` is `true`) an unset or empty `$NEEDS` fails:
the aggregate would otherwise pass on no evidence the day its `env:` line went.
"""
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ROOT / ".github" / "workflows" / "rust.yaml"
AGGREGATE = "charter"
SCOPE = "change-scope"

# Jobs the aggregate does not wait for, each with why.
NOT_CHARTER = {
    "cl-metadata": "required by name in the ruleset already",
    "fmt": "required by name in the ruleset already",
    "clippy": "required by name in the ruleset already",
    "test": "required by name in the ruleset already (Test on ubuntu-latest)",
    "cross-target-abi": "required by name in the ruleset already",
    "dependency-advisories": "turns red when the advisory database changes, not when the CL does",
    "wasm32-status": "informational: continue-on-error, tracks a known gap",
}

JOB = re.compile(r"^  ([A-Za-z0-9_-]+):\s*(#.*)?$")
NEED = re.compile(r"^      - ([A-Za-z0-9_-]+)\s*(#.*)?$")


def jobs_of(workflow):
    """Each job id of a workflow, with the lines of its block."""
    jobs, current, inside = {}, None, False
    for line in workflow.splitlines():
        if not inside:
            inside = line.rstrip() == "jobs:"
            continue
        found = JOB.match(line)
        if found:
            current = jobs.setdefault(found[1], [])
        elif current is not None:
            current.append(line)
    return jobs


def needs_of(block):
    """The ids in a job's block-style `needs:` list."""
    needed, reading = [], False
    for line in block:
        if line.rstrip() == "    needs:":
            reading = True
        elif reading and (found := NEED.match(line)):
            needed.append(found[1])
        elif reading and line.strip() and not line.lstrip().startswith("#"):
            break
    return needed


def structure_faults(workflow):
    """What is wrong with how the aggregate is wired, as sentences."""
    jobs = jobs_of(workflow)
    if AGGREGATE not in jobs:
        return [f"no `{AGGREGATE}` job in {WORKFLOW.name}"], []
    needed = needs_of(jobs[AGGREGATE])
    faults = []
    if "    if: always()" not in (line.rstrip() for line in jobs[AGGREGATE]):
        faults.append(
            f"`{AGGREGATE}` must carry `if: always()`: without it a failed need skips the "
            f"job, and a skipped required check does not block a merge"
        )
    if SCOPE not in needed:
        faults.append(f"`{AGGREGATE}` must need `{SCOPE}`: its output says when a skip is expected")
    for job in sorted(set(jobs) - set(needed) - set(NOT_CHARTER) - {AGGREGATE}):
        faults.append(
            f"job `{job}` is neither needed by `{AGGREGATE}` nor listed in NOT_CHARTER "
            f"(scripts/check_charter_jobs.py). Add it to the `needs:` list, or to "
            f"NOT_CHARTER with the reason it does not gate a merge"
        )
    for job in sorted(set(needed) - set(jobs)):
        faults.append(f"`{AGGREGATE}` needs `{job}`, which is not a job")
    for job in sorted(set(needed) & set(NOT_CHARTER)):
        faults.append(f"`{job}` is both needed by `{AGGREGATE}` and listed in NOT_CHARTER")
    for job in sorted(set(NOT_CHARTER) - set(jobs)):
        faults.append(f"NOT_CHARTER lists `{job}`, which is not a job")
    return faults, needed


def result_faults(needs, needed):
    """Which needed jobs did not pass, as sentences."""
    faults = []
    for job in sorted(set(needed) - set(needs)):
        faults.append(f"`{job}` is in the workflow's `needs:` list but reported no result")
    docs_only = needs.get(SCOPE, {}).get("outputs", {}).get("docs_only") == "true"
    for job in sorted(needs):
        result = needs[job].get("result")
        if result == "success" or (result == "skipped" and docs_only):
            continue
        why = " (a skip is expected only on a docs-only CL)" if result == "skipped" else ""
        faults.append(f"`{job}` ended `{result}`{why}")
    return faults


def main():
    faults, needed = structure_faults(WORKFLOW.read_text(encoding="utf-8"))
    reported = os.environ.get("NEEDS", "").strip()
    if not reported and os.environ.get("GITHUB_ACTIONS") == "true":
        faults.append(
            "$NEEDS is unset or empty in CI, so no job's result was read; the step's "
            "`env:` must set `NEEDS: ${{ toJSON(needs) }}`"
        )
    elif reported:
        faults += result_faults(json.loads(reported), needed)
    for fault in faults:
        print(f"FAIL {fault}")
    if faults:
        return 1
    if reported:
        print(f"OK: all {len(needed)} charter jobs passed")
    else:
        print(
            f"OK: `{AGGREGATE}` needs {len(needed)} jobs and {len(NOT_CHARTER)} are left out "
            f"with a reason (workflow only: $NEEDS is unset, so no results were read)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
