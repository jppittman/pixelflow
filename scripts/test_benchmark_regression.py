"""Unit and integration tests for scripts/benchmark_regression.py.

Exercises path classification, bencher/gh-pages parsing, candidate capping,
and end-to-end same-runner A/B confirmation using a temporary git repository
and a faked `cargo` binary on PATH.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).parent))
import benchmark_regression as br


FAKE_CARGO = """#!{python}
import json, os, re, sys

args = sys.argv[1:]
cwd = os.getcwd()
is_base = "base-worktree" in cwd

if args[:1] == ["metadata"]:
    print(os.environ["FAKE_METADATA"])
    sys.exit(0)

if args[:1] == ["bench"]:
    pkg = args[args.index("-p") + 1]
    target = args[args.index("--bench") + 1]

    if "--no-run" in args:
        missing = set(json.loads(os.environ.get("FAKE_BASE_MISSING_TARGETS", "[]")))
        if is_base and f"{{pkg}}/{{target}}" in missing:
            sys.stderr.write("error: no bench target named " + target + "\\n")
            sys.exit(101)
        sys.exit(0)

    if "--list" in args:
        lists = json.loads(os.environ["FAKE_LISTS"])
        for name in lists.get(f"{{pkg}}/{{target}}", []):
            print(f"{{name}}: benchmark")
        sys.exit(0)

    # Filtered bencher run
    regex = args[-1]
    pattern = re.compile(regex)
    key = "base" if is_base else "head"
    samples_file = os.environ["FAKE_SAMPLES_STATE"]
    with open(samples_file, "r", encoding="utf-8") as fh:
        state = json.load(fh)
    timings = state[key]
    for name, values in timings.items():
        if pattern.search(name) and values:
            val = values.pop(0)
            print(f"test {{name}} ... bench: {{val:,}} ns/iter (+/- 10)")
    with open(samples_file, "w", encoding="utf-8") as fh:
        json.dump(state, fh)
    sys.exit(0)

sys.stderr.write(f"unexpected cargo invocation: {{args}}\\n")
sys.exit(2)
"""


def run_git(repo: Path, *args: str) -> str:
    env = dict(
        os.environ,
        GIT_AUTHOR_NAME="Test",
        GIT_AUTHOR_EMAIL="test@example.com",
        GIT_COMMITTER_NAME="Test",
        GIT_COMMITTER_EMAIL="test@example.com",
    )
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    return proc.stdout.strip()


def init_repo_with_commits(tmp: Path, files_per_commit: list[dict[str, str]]) -> Path:
    repo = tmp / "repo"
    repo.mkdir()
    run_git(repo, "init", "-b", "main")
    for idx, files in enumerate(files_per_commit, start=1):
        for rel, content in files.items():
            full = repo / rel
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(content, encoding="utf-8")
        run_git(repo, "add", "-A")
        run_git(repo, "commit", "-m", f"commit {idx}")
    return repo


def add_gh_pages_branch(repo: Path, entries: list[dict]) -> None:
    run_git(repo, "checkout", "--orphan", "gh-pages")
    run_git(repo, "rm", "-rf", ".")
    data_js = repo / "dev" / "bench" / "data.js"
    data_js.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "lastUpdate": 1700000000000,
        "repoUrl": "https://github.com/example/repo",
        "entries": {"Benchmark": entries},
    }
    data_js.write_text(
        "window.BENCHMARK_DATA = " + json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    run_git(repo, "add", "-A")
    run_git(repo, "commit", "-m", "publish benchmark data")
    run_git(repo, "checkout", "main")


class ClassifyChangesTests(unittest.TestCase):
    def test_skippable_paths(self):
        skippable = [
            "docs/process/POSTSUBMIT.md",
            "README.md",
            ".github/workflows/benchmark_regression.yaml",
            "pixelflow-runtime/tests/display_driver_tests.rs",
            "pixelflow-compiler/src/tests/sema.rs",
            "core-term/src/ansi/tests.rs",
            "core-term/src/foo_test.rs",
            "core-term/src/bar_tests.rs",
            "scripts/test_benchmark_regression.py",
        ]
        for path in skippable:
            with self.subTest(path=path):
                self.assertTrue(br.is_skippable_path(path))

    def test_non_skippable_paths(self):
        not_skippable = [
            "core-term/src/terminal_app.rs",
            "core-term/benches/build_scene.rs",
            "Cargo.toml",
            "Cargo.lock",
            "pixelflow-ir/src/kernel.rs",
            "scripts/benchmark_regression.py",
        ]
        for path in not_skippable:
            with self.subTest(path=path):
                self.assertFalse(br.is_skippable_path(path))

    def test_classify_skips_test_doc_workflow_only_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = init_repo_with_commits(
                Path(tmp),
                [
                    {"src/lib.rs": "pub fn f() {}\n"},
                    {
                        "docs/guide.md": "hello\n",
                        ".github/workflows/ci.yaml": "name: ci\n",
                        "crate-a/tests/unit.rs": "#[test] fn t() {}\n",
                    },
                ],
            )
            skip, _ = br.classify_changed_files(repo, "HEAD~1", "HEAD")
            self.assertTrue(skip)

    def test_classify_runs_on_runtime_or_bench_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = init_repo_with_commits(
                Path(tmp),
                [
                    {"src/lib.rs": "pub fn f() {}\n"},
                    {
                        "docs/guide.md": "hello\n",
                        "src/lib.rs": "pub fn f() { let _ = 1; }\n",
                    },
                ],
            )
            skip, _ = br.classify_changed_files(repo, "HEAD~1", "HEAD")
            self.assertFalse(skip)

    def test_classify_conservative_when_head_tilde_1_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = init_repo_with_commits(
                Path(tmp), [{"docs/only.md": "initial\n"}]
            )
            skip, _ = br.classify_changed_files(repo, "HEAD~1", "HEAD")
            self.assertFalse(skip)


class ParsingAndCandidateTests(unittest.TestCase):
    def test_parse_bencher_output_handles_commas_and_noise(self):
        sample = """
running 2 tests
test pixelflow_single_char/A_linear ... bench:      74,583 ns/iter (+/- 1,234)
some extra stdout line
test send_latency_ns/spsc           ... bench:           5 ns/iter (+/- 1)
"""
        parsed = br.parse_bencher_output(sample)
        self.assertEqual(
            parsed,
            {
                "pixelflow_single_char/A_linear": 74583.0,
                "send_latency_ns/spsc": 5.0,
            },
        )

    def test_load_previous_baseline_skips_current_sha_on_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = init_repo_with_commits(
                Path(tmp),
                [
                    {"src/lib.rs": "v1\n"},
                    {"src/lib.rs": "v2\n"},
                ],
            )
            head_sha = run_git(repo, "rev-parse", "HEAD")
            prev_sha = run_git(repo, "rev-parse", "HEAD~1")
            add_gh_pages_branch(
                repo,
                [
                    {
                        "commit": {"id": prev_sha},
                        "benches": [{"name": "bench_a", "value": 1000}],
                    },
                    {
                        "commit": {"id": head_sha},
                        "benches": [{"name": "bench_a", "value": 2500}],
                    },
                ],
            )
            baseline_sha, benches = br.load_previous_baseline(
                repo, "gh-pages", head_sha
            )
            self.assertEqual(baseline_sha, prev_sha)
            self.assertEqual(benches, {"bench_a": 1000.0})

    def test_find_candidates_sorts_and_caps(self):
        current = {"a": 125.0, "b": 150.0, "c": 300.0, "d": 200.0}
        baseline = {"a": 100.0, "b": 100.0, "c": 100.0, "d": 100.0}
        cands = br.find_candidates(current, baseline, threshold=1.25, max_candidates=2)
        self.assertEqual([c.name for c in cands], ["c", "d"])


class EndToEndConfirmationTests(unittest.TestCase):
    def run_confirm_cli(
        self,
        tmp: Path,
        current_output: str,
        baseline_benches: list[dict],
        head_timings: dict[str, list[int]],
        base_timings: dict[str, list[int]],
        missing_base_targets: list[str] | None = None,
    ) -> tuple[subprocess.CompletedProcess, dict[str, str], Path, Path]:
        repo = init_repo_with_commits(
            tmp,
            [
                {"crate-a/src/lib.rs": "pub fn v() -> u32 { 1 }\n"},
                {"crate-a/src/lib.rs": "pub fn v() -> u32 { 2 }\n"},
            ],
        )
        head_sha = run_git(repo, "rev-parse", "HEAD")
        prev_sha = run_git(repo, "rev-parse", "HEAD~1")
        add_gh_pages_branch(
            repo,
            [
                {"commit": {"id": prev_sha}, "benches": baseline_benches},
                {"commit": {"id": head_sha}, "benches": baseline_benches},
            ],
        )

        bin_dir = tmp / "fake-bin"
        bin_dir.mkdir()
        fake_cargo = bin_dir / "cargo"
        fake_cargo.write_text(
            FAKE_CARGO.format(python=sys.executable), encoding="utf-8"
        )
        fake_cargo.chmod(0o755)

        samples_state = tmp / "samples.json"
        samples_state.write_text(
            json.dumps({"head": head_timings, "base": base_timings}),
            encoding="utf-8",
        )

        output_file = tmp / "output.txt"
        output_file.write_text(current_output, encoding="utf-8")
        report_file = tmp / "confirmed_report.md"
        gh_output = tmp / "github_output.txt"

        metadata = {
            "packages": [
                {
                    "name": "crate-a",
                    "targets": [
                        {"name": "bench_hot", "kind": ["bench"]},
                        {"name": "bench_new", "kind": ["bench"]},
                    ],
                }
            ]
        }
        lists = {
            "crate-a/bench_hot": ["hot/fast", "hot/slow"],
            "crate-a/bench_new": ["new/only_on_head"],
        }

        env = dict(
            os.environ,
            PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            FAKE_METADATA=json.dumps(metadata),
            FAKE_LISTS=json.dumps(lists),
            FAKE_SAMPLES_STATE=str(samples_state),
            FAKE_BASE_MISSING_TARGETS=json.dumps(missing_base_targets or []),
        )
        proc = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("benchmark_regression.py")),
                "confirm-regressions",
                "--repo-root",
                str(repo),
                "--current-output",
                str(output_file),
                "--gh-pages-ref",
                "gh-pages",
                "--head-sha",
                head_sha,
                "--base-ref",
                "HEAD~1",
                "--threshold",
                "1.25",
                "--rounds",
                "3",
                "--max-candidates",
                "10",
                "--time-budget-secs",
                "60",
                "--report-out",
                str(report_file),
                "--github-output",
                str(gh_output),
            ],
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        outputs = dict(
            line.split("=", 1)
            for line in gh_output.read_text(encoding="utf-8").splitlines()
            if "=" in line
        )
        return proc, outputs, report_file, repo

    def test_noisy_runner_candidate_dismissed_by_same_runner_ab(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Single sample is 2.0x slower than gh-pages, but on the same VM
            # HEAD and HEAD~1 both measure ~2000 ns (ratio 1.02 <= 1.25).
            proc, outputs, report_file, repo = self.run_confirm_cli(
                Path(tmp),
                current_output="test hot/fast ... bench: 2,000 ns/iter (+/- 10)\n",
                baseline_benches=[{"name": "hot/fast", "value": 1000}],
                head_timings={"hot/fast": [2040, 2020, 2060]},
                base_timings={"hot/fast": [2000, 1990, 2010]},
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual(outputs["candidates"], "1")
            self.assertEqual(outputs["confirmed"], "false")
            self.assertEqual(outputs["confirmed_count"], "0")
            self.assertFalse(report_file.exists())
            # Temporary worktree must be cleaned up.
            worktrees = run_git(repo, "worktree", "list")
            self.assertEqual(len(worktrees.splitlines()), 1)

    def test_real_regression_confirmed_and_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Paired median: HEAD=1600 vs HEAD~1=1000 => 1.60x > 1.25x.
            proc, outputs, report_file, repo = self.run_confirm_cli(
                Path(tmp),
                current_output=(
                    "test hot/fast ... bench: 1,050 ns/iter (+/- 5)\n"
                    "test hot/slow ... bench: 1,650 ns/iter (+/- 10)\n"
                ),
                baseline_benches=[
                    {"name": "hot/fast", "value": 1000},
                    {"name": "hot/slow", "value": 1000},
                ],
                head_timings={"hot/slow": [1580, 1600, 1640]},
                base_timings={"hot/slow": [990, 1000, 1020]},
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual(outputs["candidates"], "1")
            self.assertEqual(outputs["confirmed"], "true")
            self.assertEqual(outputs["confirmed_count"], "1")
            self.assertTrue(report_file.exists())
            report = report_file.read_text(encoding="utf-8")
            self.assertIn("`hot/slow`", report)
            self.assertIn("1,000", report)
            self.assertIn("1,600", report)
            self.assertIn("+60.0%", report)
            worktrees = run_git(repo, "worktree", "list")
            self.assertEqual(len(worktrees.splitlines()), 1)

    def test_missing_target_in_base_is_skipped_gracefully(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc, outputs, report_file, _ = self.run_confirm_cli(
                Path(tmp),
                current_output="test new/only_on_head ... bench: 3,000 ns/iter (+/- 5)\n",
                baseline_benches=[{"name": "new/only_on_head", "value": 1000}],
                head_timings={"new/only_on_head": [3000, 3000, 3000]},
                base_timings={},
                missing_base_targets=["crate-a/bench_new"],
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual(outputs["confirmed"], "false")
            self.assertFalse(report_file.exists())


FAKE_GH = """#!{python}
import os, sys

args = sys.argv[1:]
with open(os.environ["GH_LOG"], "a", encoding="utf-8") as fh:
    fh.write(" ".join(args) + "\\n")

if args[:2] == ["label", "create"]:
    sys.exit(0)
if args[:2] == ["issue", "list"]:
    print(os.environ.get("FAKE_EXISTING", ""))
    sys.exit(0)
if args[:2] == ["issue", "view"]:
    print(os.environ.get("FAKE_ISSUE_BODY", ""))
    sys.exit(0)
if args[:1] == ["api"]:
    print(os.environ.get("FAKE_COMMENTS", ""))
    sys.exit(0)
if args[:2] in (["issue", "comment"], ["issue", "create"]):
    body = args[args.index("--body") + 1]
    with open(os.environ["GH_BODY"], "w", encoding="utf-8") as fh:
        fh.write(body)
    sys.exit(0)
sys.exit(1)
"""


class WorkflowIssueDedupTests(unittest.TestCase):
    def _extract_issue_step_script(self, full_sha: str) -> str:
        import textwrap

        wf_path = (
            Path(__file__).resolve().parent.parent
            / ".github"
            / "workflows"
            / "benchmark_regression.yaml"
        )
        wf = wf_path.read_text(encoding="utf-8")
        start = wf.index("      - name: Open performance regression issue")
        run_start = wf.index("        run: |", start) + len("        run: |\n")
        next_step = wf.index("\n      - name: Fail on confirmed regression", run_start)
        raw_script = textwrap.dedent(wf[run_start:next_step])
        return (
            raw_script.replace("${{ github.sha }}", full_sha)
            .replace("${{ github.server_url }}", "https://github.com")
            .replace("${{ github.repository }}", "jppittman/pixelflow")
            .replace("${{ github.run_id }}", "99999")
        )

    def _run_issue_step(
        self,
        tmp: Path,
        full_sha: str,
        existing: str,
        issue_body: str = "",
        comments: str = "",
    ) -> tuple[subprocess.CompletedProcess, str, str]:
        repo = init_repo_with_commits(tmp, [{"src/lib.rs": "pub fn x() {}\n"}])
        bin_dir = tmp / "fake-gh-bin"
        bin_dir.mkdir()
        fake_gh = bin_dir / "gh"
        fake_gh.write_text(FAKE_GH.format(python=sys.executable), encoding="utf-8")
        fake_gh.chmod(0o755)

        (repo / "benchmark_results").mkdir()
        (repo / "benchmark_results" / "confirmed_report.md").write_text(
            "| `bench_x` | 100 | 150 | +50.0% |\n", encoding="utf-8"
        )
        log_file = tmp / "gh.log"
        body_file = tmp / "gh.body"

        env = dict(
            os.environ,
            PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            GH_LOG=str(log_file),
            GH_BODY=str(body_file),
            FAKE_EXISTING=existing,
            FAKE_ISSUE_BODY=issue_body,
            FAKE_COMMENTS=comments,
        )
        script = self._extract_issue_step_script(full_sha)
        proc = subprocess.run(
            ["bash", "-c", script],
            cwd=repo,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        log = log_file.read_text(encoding="utf-8") if log_file.exists() else ""
        body = body_file.read_text(encoding="utf-8") if body_file.exists() else ""
        return proc, log, body

    def test_posts_once_and_dedups_retries_across_comments_and_body(self):
        full_sha = "a" * 40
        marker = f"<!-- benchmark-regression-sha:{full_sha} -->"

        with tempfile.TemporaryDirectory() as tmp:
            proc, log, body = self._run_issue_step(
                Path(tmp), full_sha, existing="1498", issue_body="old", comments="other"
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("issue comment 1498", log)
            self.assertIn(marker, body)
            self.assertIn("`bench_x`", body)

        with tempfile.TemporaryDirectory() as tmp:
            proc, log, _ = self._run_issue_step(
                Path(tmp),
                full_sha,
                existing="1498",
                issue_body="old",
                comments=f"{marker}\nprevious report",
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertNotIn("issue comment", log)

        with tempfile.TemporaryDirectory() as tmp:
            proc, log, _ = self._run_issue_step(
                Path(tmp),
                full_sha,
                existing="1498",
                issue_body=f"{marker}\ninitial issue",
                comments="",
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertNotIn("issue comment", log)

        with tempfile.TemporaryDirectory() as tmp:
            proc, log, body = self._run_issue_step(Path(tmp), full_sha, existing="")
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("issue create", log)
            self.assertIn(marker, body)


if __name__ == "__main__":
    unittest.main()
