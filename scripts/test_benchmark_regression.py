"""Unit and integration tests for scripts/benchmark_regression.py.

Exercises path classification, bencher/gh-pages parsing, attribution of a
flagged benchmark to a push, candidate capping, and end-to-end same-runner A/B
confirmation using a temporary git repository and a faked `cargo` binary on
PATH. The recorded inputs of a real run are in testdata/benchmark_regression/.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).parent))
import benchmark_regression as br


class PairedHistoryTests(unittest.TestCase):
    def test_student_cdf_at_known_quantiles(self):
        for df, x in [(1, 6.313752), (2, 2.919986), (3, 2.353363),
                      (4, 2.131847), (22, 1.717144)]:
            self.assertAlmostEqual(br.student_cdf(x, df), 0.95, places=6)
            self.assertAlmostEqual(br.student_cdf(-x, df), 0.05, places=6)

    def test_history_informs_noise_only(self):
        current = dict(n=3, mean=math.log(1.35), sd=0.01)
        old = dict(n=3, mean=-4, sd=0.30)
        probability = br.slowdown_probability(current, [old], 1.25)
        self.assertLess(probability, 0.95)
        self.assertGreater(br.slowdown_probability(current, [], 1.25), 0.95)
        old["mean"] = 4
        self.assertEqual(probability, br.slowdown_probability(current, [old], 1.25))
        self.assertEqual(br.slowdown_probability(current, [], 1.35), 0.5)

    def test_history_reuses_other_pushes_once(self):
        plan = br.AbPlan([br.Candidate("x", 150, 100, 1.5)], {"x": ("pkg", "target")}, "base", 3, 100, 1.25)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "history.json"
            def record(sha, values):
                return br.record_history(path, sha, plan, {"x": values}, {"x": [100] * 3})

            self.assertEqual(record("first", [99, 100, 101])[0], [])
            for _ in range(2):
                confirmed, report = record("second", [150] * 3)
                self.assertIn("| 3 | 1 | +50.00%", report)
                self.assertEqual(len(confirmed), 1)
            self.assertEqual(len(next(iter(json.loads(path.read_text()).values()))), 2)


FAKE_CARGO = """#!{python}
import json, os, re, sys

args = sys.argv[1:]
cwd = os.getcwd()
is_base = "base-worktree" in cwd
side = "base" if is_base else "head"
missing = set(json.loads(os.environ.get("FAKE_BASE_MISSING_TARGETS", "[]")))


def fail_if_asked(step):
    if step in json.loads(os.environ.get("FAKE_FAIL", "[]")):
        sys.stderr.write("error: fake failure of " + step + "\\n")
        sys.exit(101)


if args[:1] == ["metadata"]:
    fail_if_asked(f"metadata {{side}}")
    raw = os.environ["FAKE_METADATA"]
    metadata = json.loads(raw)
    if is_base:
        metadata = json.loads(raw.replace(metadata["workspace_root"], cwd))
        for pkg in metadata["packages"]:
            pkg["targets"] = [
                t for t in pkg["targets"] if f"{{pkg['name']}}/{{t['name']}}" not in missing
            ]
    print(json.dumps(metadata))
    sys.exit(0)

if args[:1] == ["bench"]:
    pkg = args[args.index("-p") + 1]
    target = args[args.index("--bench") + 1]

    if "--no-run" in args:
        fail_if_asked(f"build {{side}} {{pkg}}/{{target}}")
        if is_base and f"{{pkg}}/{{target}}" in missing:
            sys.stderr.write("error: no bench target named " + target + "\\n")
            sys.exit(101)
        sys.exit(0)

    if "--list" in args:
        fail_if_asked(f"list {{side}} {{pkg}}/{{target}}")
        lists = json.loads(os.environ["FAKE_LISTS"])
        for name in lists.get(f"{{pkg}}/{{target}}", []):
            print(f"{{name}}: benchmark")
        sys.exit(0)

    # Filtered bencher run
    fail_if_asked(f"run {{side}} {{pkg}}/{{target}}")
    regex = args[-1]
    pattern = re.compile(regex)
    # Optionally key timings by the checked-out commit SHA so tests can prove
    # which commit is checked out in base-worktree (e.g. push `before` vs HEAD~1).
    commit_samples_env = os.environ.get("FAKE_COMMIT_SAMPLES")
    if commit_samples_env:
        import subprocess
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, text=True
        ).strip()
        commit_map = json.loads(commit_samples_env)
        timings = commit_map[sha]
        state_file = os.environ["FAKE_SAMPLES_STATE"]
        with open(state_file, encoding="utf-8") as fh:
            state = json.load(fh)
        idx = state.get(sha, 0)
        for name, val in timings.items():
            if pattern.search(name):
                print(f"test {{name}} ... bench: {{val + idx - 1:,}} ns/iter (+/- 10)")
        state[sha] = idx + 1
        with open(state_file, "w", encoding="utf-8") as fh:
            json.dump(state, fh)
        sys.exit(0)

    samples_file = os.environ["FAKE_SAMPLES_STATE"]
    with open(samples_file, "r", encoding="utf-8") as fh:
        state = json.load(fh)
    timings = state[side]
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


RECORDED = Path(__file__).parent / "testdata" / "benchmark_regression"
REPO_ROOT = Path(__file__).resolve().parent.parent


def load_recorded(name: str) -> dict:
    return json.loads((RECORDED / name).read_text(encoding="utf-8"))


def metadata_for(packages: list[dict], root: Path) -> dict:
    """`cargo metadata --no-deps` output for recorded packages, rooted at `root`."""
    return {
        "workspace_root": str(root),
        "packages": [
            {
                "name": pkg["name"],
                "manifest_path": str(root / pkg["dir"] / "Cargo.toml"),
                "dependencies": [
                    {"name": Path(dep).name, "path": str(root / dep)}
                    for dep in pkg["path_dependencies"]
                ],
                "targets": [
                    {"name": target, "kind": ["bench"]}
                    for target in pkg["bench_targets"]
                ],
            }
            for pkg in packages
        ],
    }


def recorded_attribution(recorded: dict, changed: list[str]) -> br.Attribution:
    return br.Attribution(
        workspace=br.workspace_from_metadata(
            metadata_for(recorded["packages"], Path("/ws"))
        ),
        name_to_target={
            name: tuple(key.split("/"))
            for key, names in recorded["bench_lists"].items()
            for name in names
        },
        unlisted=(),
        changed=tuple(changed),
    )


def recorded_candidates(recorded: dict) -> list[br.Candidate]:
    current, baseline = recorded["current"], recorded["baseline"]
    return br.find_candidates(current, baseline, 1.25, max_candidates=len(current))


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

    def test_classify_two_commit_push_runtime_then_docs_does_not_skip(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = init_repo_with_commits(
                Path(tmp),
                [
                    {"src/lib.rs": "pub fn f() -> u32 { 1 }\n"},
                    {"src/lib.rs": "pub fn f() -> u32 { 2 }\n"},
                    {"docs/guide.md": "update docs after runtime change\n"},
                ],
            )
            before_sha = run_git(repo, "rev-parse", "HEAD~2")
            # HEAD~1..HEAD alone is docs-only, so using HEAD~1 would wrongly skip.
            skip_head_parent, _ = br.classify_changed_files(repo, "HEAD~1", "HEAD")
            self.assertTrue(skip_head_parent)
            # Using the push's `before` SHA catches the earlier runtime commit.
            skip_push_range, reason = br.classify_changed_files(repo, before_sha, "HEAD")
            self.assertFalse(skip_push_range)
            self.assertIn("src/lib.rs", reason)

    def test_classify_two_commit_push_all_skippable_skips(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = init_repo_with_commits(
                Path(tmp),
                [
                    {"src/lib.rs": "pub fn f() -> u32 { 1 }\n"},
                    {"crate-a/tests/unit.rs": "#[test] fn t() {}\n"},
                    {"docs/guide.md": "docs\n"},
                ],
            )
            before_sha = run_git(repo, "rev-parse", "HEAD~2")
            skip, _ = br.classify_changed_files(repo, before_sha, "HEAD")
            self.assertTrue(skip)

    def test_classify_conservative_on_zero_empty_or_missing_before_sha(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = init_repo_with_commits(
                Path(tmp),
                [
                    {"src/lib.rs": "pub fn f() -> u32 { 1 }\n"},
                    {"docs/only.md": "docs-only tip commit\n"},
                ],
            )
            for bad_base in ("", "0" * 40, "f" * 40):
                with self.subTest(base=bad_base):
                    skip, _ = br.classify_changed_files(repo, bad_base, "HEAD")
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


class AttributionTests(unittest.TestCase):
    def test_closure_follows_path_dependencies_of_every_kind(self):
        packages = [
            {"name": "app", "dir": "app", "path_dependencies": ["lib", "../outside"],
             "bench_targets": ["b"]},
            {"name": "lib", "dir": "lib", "path_dependencies": ["lib/macros"],
             "bench_targets": []},
            {"name": "macros", "dir": "lib/macros", "path_dependencies": [],
             "bench_targets": []},
            {"name": "other", "dir": "other", "path_dependencies": [],
             "bench_targets": []},
        ]
        workspace = br.workspace_from_metadata(metadata_for(packages, Path("/ws")))
        self.assertEqual(
            workspace.closure["app"], {"app", "lib", "lib/macros", "../outside"}
        )
        self.assertEqual(workspace.closure["other"], {"other"})
        self.assertEqual(workspace.bench_targets, (("app", "b"),))

    def test_attributable_change(self):
        closure = frozenset({"actor-scheduler", "actor-scheduler-macros"})
        cases = [
            (["pixelflow-search/src/runtime.rs", "scripts/x.txt"], None),
            (["actor-scheduler-extra/src/lib.rs"], None),
            (["actor-scheduler/tests/it.rs", "actor-scheduler/README.md"], None),
            (["actor-scheduler/benches/bench_latency.rs"],
             "actor-scheduler/benches/bench_latency.rs"),
            (["actor-scheduler-macros/src/lib.rs"], "actor-scheduler-macros/src/lib.rs"),
            (["docs/a.md", "Cargo.lock"], "Cargo.lock"),
            ([".cargo/config.toml"], ".cargo/config.toml"),
            (["rust-toolchain.toml"], "rust-toolchain.toml"),
        ]
        for changed, expected in cases:
            with self.subTest(changed=changed):
                self.assertEqual(
                    br.attributable_change(tuple(changed), closure), expected
                )

    def test_recorded_push_919bae79b_attributes_nothing(self):
        recorded = load_recorded("push_919bae79b.json")
        candidates = recorded_candidates(recorded)
        self.assertEqual(len(candidates), 23)
        # What the old gate did with them: the ten largest ratios, all one package.
        old_top = candidates[: br.DEFAULT_MAX_CANDIDATES]
        attribution = recorded_attribution(recorded, recorded["changed_files"])
        self.assertEqual(
            {attribution.name_to_target[c.name][0] for c in old_top},
            {"actor-scheduler"},
        )
        for blamed in recorded["old_gate_confirmed"]:
            self.assertIn(blamed["name"], [c.name for c in old_top])

        triage = br.triage_candidates(candidates, attribution, br.DEFAULT_MAX_CANDIDATES)
        self.assertEqual(triage.gated, [])
        self.assertEqual(triage.report_only, [])
        self.assertEqual(
            sorted(d.candidate.name for d in triage.unmeasured),
            sorted(c.name for c in candidates),
        )
        reasons = {d.reason for d in triage.unmeasured}
        self.assertEqual(
            reasons,
            {
                "the push changes no file `actor-scheduler` is built from",
                "the push changes no file `pixelflow-ir` is built from",
            },
        )

    def test_scheduler_push_reports_scheduler_benchmarks_without_gating(self):
        recorded = load_recorded("push_919bae79b.json")
        candidates = recorded_candidates(recorded)
        attribution = recorded_attribution(recorded, ["actor-scheduler/src/lib.rs"])
        triage = br.triage_candidates(candidates, attribution, 10)
        self.assertEqual(triage.gated, [])
        self.assertEqual(len(triage.report_only), 10)
        # One slot per bench target before any target gets a second.
        first_turn = [attribution.name_to_target[c.name] for c in triage.report_only[:4]]
        self.assertEqual(len(set(first_turn)), 4)
        self.assertEqual(len(triage.unmeasured), 13)
        by_reason: dict[str, list[str]] = {}
        for item in triage.unmeasured:
            by_reason.setdefault(item.reason, []).append(item.candidate.name)
        self.assertEqual(
            sorted(by_reason["the push changes no file `pixelflow-ir` is built from"]),
            ["traverse/dag_descendants_alloc", "traverse/dag_descendants_in_scratch_reused"],
        )
        self.assertEqual(len(by_reason["over the cap of 10 A/B candidates"]), 11)

    def test_gated_candidates_are_not_starved_by_larger_noisy_ratios(self):
        recorded = load_recorded("push_919bae79b.json")
        candidates = recorded_candidates(recorded)
        # A lockfile change can move anything, so all 23 are attributable. The
        # two pixelflow-ir ones have the smallest ratios of the lot and the old
        # ratio-sorted cut never reached them.
        attribution = recorded_attribution(recorded, ["Cargo.lock"])
        triage = br.triage_candidates(candidates, attribution, 10)
        self.assertEqual(
            sorted(c.name for c in triage.gated),
            ["traverse/dag_descendants_alloc", "traverse/dag_descendants_in_scratch_reused"],
        )
        self.assertEqual(len(triage.report_only), 8)
        self.assertEqual(len(triage.unmeasured), 13)
        self.assertEqual(
            {d.reason for d in triage.unmeasured}, {"over the cap of 10 A/B candidates"}
        )
        everything = triage.gated + triage.report_only + [d.candidate for d in triage.unmeasured]
        self.assertEqual(sorted(c.name for c in everything), sorted(c.name for c in candidates))

    def test_unmapped_candidate_is_unmeasured_with_a_reason(self):
        cand = br.Candidate(name="ghost", current_ns=2.0, baseline_ns=1.0, ratio=2.0)
        attribution = br.Attribution(
            workspace=br.Workspace(closure={}, bench_targets=()),
            name_to_target={},
            unlisted=(),
            changed=("Cargo.lock",),
        )
        triage = br.triage_candidates([cand], attribution, 10)
        self.assertEqual(
            triage.unmeasured,
            [
                br.Unmeasured(
                    cand, br.Cause.EXCLUDED, "no cargo bench target lists this name"
                )
            ],
        )

    def test_report_only_table_matches_the_bench_files(self):
        listed = {(e.package, e.target) for e in br.REPORT_ONLY}
        self.assertEqual(len(listed), len(br.REPORT_ONLY), "duplicate REPORT_ONLY entry")
        tracked = subprocess.run(
            ["git", "ls-files", "*/benches/*.rs"],
            cwd=REPO_ROOT, text=True, capture_output=True, check=True,
        ).stdout.split()
        spawning = set()
        for rel in tracked:
            parts = Path(rel).parts
            if len(parts) != 3:
                continue
            text = (REPO_ROOT / rel).read_text(encoding="utf-8")
            if any(marker in text for marker in br.THREAD_SPAWN_MARKERS):
                spawning.add((parts[0], Path(rel).stem))
        self.assertEqual(
            listed - spawning, set(),
            "REPORT_ONLY names a bench file that is gone or no longer spawns threads",
        )
        self.assertEqual(
            spawning - listed, set(),
            "a bench file spawns threads; add it to REPORT_ONLY (with a name prefix "
            "if only some of its benchmarks cross threads) so it cannot fail the gate on host noise",
        )


class EndToEndConfirmationTests(unittest.TestCase):
    def run_confirm_cli(
        self,
        tmp: Path,
        current_output: str,
        baseline_benches: list[dict],
        head_timings: dict[str, list[int]],
        base_timings: dict[str, list[int]],
        missing_base_targets: list[str] | None = None,
        commits: list[dict[str, str]] | None = None,
        base_ref: str = "HEAD~1",
        commit_samples_fn=None,
        workspace: tuple[list[dict], dict[str, list[str]]] | None = None,
        fail: list[str] | None = None,
        time_budget_secs: str = "60",
    ) -> tuple[subprocess.CompletedProcess, dict[str, str], Path, Path]:
        repo = init_repo_with_commits(
            tmp,
            commits
            or [
                {"crate-a/src/lib.rs": "pub fn v() -> u32 { 1 }\n"},
                {"crate-a/src/lib.rs": "pub fn v() -> u32 { 2 }\n"},
            ],
        )
        head_sha = run_git(repo, "rev-parse", "HEAD")
        prev_sha = (
            run_git(repo, "rev-parse", "HEAD~1")
            if len(commits or [1, 2]) >= 2
            else "1" * 40
        )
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

        packages, lists = workspace or (
            [
                {
                    "name": "crate-a",
                    "dir": "crate-a",
                    "path_dependencies": [],
                    "bench_targets": ["bench_hot", "bench_new"],
                }
            ],
            {
                "crate-a/bench_hot": ["hot/fast", "hot/slow"],
                "crate-a/bench_new": ["new/only_on_head"],
            },
        )
        metadata = metadata_for(packages, repo)
        self.step_summary = tmp / "step_summary.md"

        env = dict(
            os.environ,
            PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            FAKE_METADATA=json.dumps(metadata),
            FAKE_LISTS=json.dumps(lists),
            FAKE_SAMPLES_STATE=str(samples_state),
            FAKE_BASE_MISSING_TARGETS=json.dumps(missing_base_targets or []),
            FAKE_FAIL=json.dumps(fail or []),
        )
        if commit_samples_fn is not None:
            env["FAKE_COMMIT_SAMPLES"] = json.dumps(commit_samples_fn(repo))

        resolved_arg_base = (
            run_git(repo, "rev-parse", base_ref)
            if base_ref.startswith("HEAD~") and len(commits or [1, 2]) > 1
            else base_ref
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
                resolved_arg_base,
                "--threshold",
                "1.25",
                "--rounds",
                "3",
                "--max-candidates",
                "10",
                "--time-budget-secs",
                time_budget_secs,
                "--history",
                str(tmp / "history.json"),
                "--report-out",
                str(report_file),
                "--step-summary",
                str(self.step_summary),
                "--github-output",
                str(gh_output),
            ],
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        # A run that raised wrote no outputs.
        output_text = gh_output.read_text(encoding="utf-8") if gh_output.exists() else ""
        outputs = dict(
            line.split("=", 1) for line in output_text.splitlines() if "=" in line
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
            runs = list(json.loads((Path(tmp) / "history.json").read_text()).values())
            self.assertEqual(runs[0][0]["n"], 3)
            self.assertIn("Bayesian slowdown estimates", self.step_summary.read_text())
            # Temporary worktree must be cleaned up.
            worktrees = run_git(repo, "worktree", "list")
            self.assertEqual(len(worktrees.splitlines()), 1)

    def test_noisy_large_median_does_not_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc, outputs, report, _ = self.run_confirm_cli(
                Path(tmp),
                current_output="test hot/slow ... bench: 1,650 ns/iter (+/- 10)\n",
                baseline_benches=[{"name": "hot/slow", "value": 1000}],
                head_timings={"hot/slow": [900, 1600, 2400]},
                base_timings={"hot/slow": [1000] * 3},
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual(outputs["confirmed"], "false")
            self.assertFalse(report.exists())
            self.assertIn("P(slowdown > 25%)", self.step_summary.read_text())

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
            self.assertIn("+60.1%", report)
            self.assertIn("99.988%", report)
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
            # Nothing broke: there is no base to compare a new target with.
            self.assertEqual(outputs["measurement_failures"], "0")
            self.assertRegex(
                self.step_summary.read_text("utf-8"),
                r"\| the base \w{8} has no bench target `crate-a/bench_new` \|",
            )
            self.assertFalse(report_file.exists())

    def test_two_commit_push_runtime_then_docs_compares_against_before_sha(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Commit 1 (`before`): fast (1000 ns)
            # Commit 2 (`HEAD~1`): runtime regression (1600 ns)
            # Commit 3 (`HEAD`):   docs-only (still 1600 ns)
            # Comparing HEAD against HEAD~1 would see 1600 vs 1600 (1.0x) and
            # miss the regression; comparing against `before` (`HEAD~2`) sees
            # 1600 vs 1000 (1.6x) and confirms it.
            def samples_by_commit(repo: Path) -> dict[str, dict[str, int]]:
                before = run_git(repo, "rev-parse", "HEAD~2")
                mid = run_git(repo, "rev-parse", "HEAD~1")
                head = run_git(repo, "rev-parse", "HEAD")
                return {
                    before: {"hot/slow": 1000},
                    mid: {"hot/slow": 1600},
                    head: {"hot/slow": 1600},
                }

            proc, outputs, report_file, repo = self.run_confirm_cli(
                Path(tmp),
                current_output="test hot/slow ... bench: 1,600 ns/iter (+/- 10)\n",
                baseline_benches=[{"name": "hot/slow", "value": 1000}],
                head_timings={},
                base_timings={},
                commits=[
                    {"crate-a/src/lib.rs": "pub fn v() -> u32 { 1 }\n"},
                    {"crate-a/src/lib.rs": "pub fn v() -> u32 { 2 }\n"},
                    {"docs/guide.md": "docs-only follow-up commit\n"},
                ],
                base_ref="HEAD~2",
                commit_samples_fn=samples_by_commit,
            )
            before_short = run_git(repo, "rev-parse", "HEAD~2")[:8]
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual(outputs["confirmed"], "true")
            self.assertEqual(outputs["confirmed_count"], "1")
            self.assertTrue(report_file.exists())
            report = report_file.read_text(encoding="utf-8")
            self.assertIn(before_short, report)
            self.assertIn("+60.0%", report)

    def test_missing_before_sha_falls_back_to_head_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc, outputs, report_file, _ = self.run_confirm_cli(
                Path(tmp),
                current_output="test hot/slow ... bench: 1,650 ns/iter (+/- 10)\n",
                baseline_benches=[{"name": "hot/slow", "value": 1000}],
                head_timings={"hot/slow": [1599, 1600, 1601]},
                base_timings={"hot/slow": [1000, 1000, 1000]},
                base_ref="0" * 40,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual(outputs["confirmed"], "true")
            self.assertTrue(report_file.exists())
            self.assertIn("falling back to HEAD~1", proc.stderr)

    def bencher_lines(self, results: dict[str, float]) -> str:
        return "".join(
            f"test {name} ... bench: {int(value)} ns/iter (+/- 1)\n"
            for name, value in results.items()
        )

    def test_recorded_push_919bae79b_reports_no_regression(self):
        recorded = load_recorded("push_919bae79b.json")
        # A/B samples that reproduce what the old gate measured: were either
        # benchmark run, it would be "confirmed" again.
        head = {r["name"]: [r["head_median_ns"]] * 3 for r in recorded["old_gate_confirmed"]}
        base = {r["name"]: [r["base_median_ns"]] * 3 for r in recorded["old_gate_confirmed"]}
        with tempfile.TemporaryDirectory() as tmp:
            proc, outputs, report_file, _ = self.run_confirm_cli(
                Path(tmp),
                current_output=self.bencher_lines(recorded["current"]),
                baseline_benches=[
                    {"name": name, "value": value}
                    for name, value in recorded["baseline"].items()
                ],
                head_timings=head,
                base_timings=base,
                commits=[
                    {path: "before\n" for path in recorded["changed_files"]},
                    {path: "after\n" for path in recorded["changed_files"]},
                ],
                workspace=(recorded["packages"], recorded["bench_lists"]),
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual(outputs["candidates"], "23")
            self.assertEqual(outputs["attributable"], "0")
            self.assertEqual(outputs["confirmed"], "false")
            self.assertEqual(outputs["confirmed_count"], "0")
            self.assertEqual(outputs["report_only_count"], "0")
            self.assertFalse(report_file.exists())
            self.assertNotIn("[A/B round", proc.stderr)
            dropped = [l for l in proc.stderr.splitlines() if l.startswith("not measured: ")]
            self.assertEqual(len(dropped), 23)
            self.assertIn(
                "not measured: mixed_lanes_10k_each (3.85x): the push changes no "
                "file `actor-scheduler` is built from",
                dropped,
            )
            summary = self.step_summary.read_text(encoding="utf-8")
            self.assertIn("not measured: **23**, of which **0**", summary)
            self.assertIn("`control_latency_under_data_flood`", summary)

    def test_scheduler_benchmark_over_threshold_is_reported_and_does_not_fail(self):
        recorded = load_recorded("push_919bae79b.json")
        name = "mixed_lanes_10k_each"
        current = dict(recorded["baseline"])
        current[name] = recorded["current"][name]
        with tempfile.TemporaryDirectory() as tmp:
            proc, outputs, report_file, _ = self.run_confirm_cli(
                Path(tmp),
                current_output=self.bencher_lines(current),
                baseline_benches=[
                    {"name": n, "value": v} for n, v in recorded["baseline"].items()
                ],
                head_timings={name: [3330718, 3400000, 3100000]},
                base_timings={name: [2199367, 2100000, 2300000]},
                commits=[
                    {"actor-scheduler/src/lib.rs": "before\n"},
                    {"actor-scheduler/src/lib.rs": "after\n"},
                ],
                workspace=(recorded["packages"], recorded["bench_lists"]),
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual(outputs["candidates"], "1")
            self.assertEqual(outputs["attributable"], "1")
            self.assertEqual(outputs["confirmed"], "false")
            self.assertEqual(outputs["report_only_count"], "1")
            # The issue step posts this file.
            report = report_file.read_text(encoding="utf-8")
            self.assertTrue(report.startswith("Reported only, not gating"), report)
            self.assertIn("| `mixed_lanes_10k_each` |", report)
            self.assertIn("[A/B round 3/3] actor-scheduler/bench_throughput", proc.stderr)
            self.assertIn(
                "samples (HEAD/base per round): mixed_lanes_10k_each: "
                "3,330,718/2,199,367=1.51x, 3,400,000/2,100,000=1.62x, "
                "3,100,000/2,300,000=1.35x",
                proc.stderr,
            )
            self.assertIn("reported only, not gating: mixed_lanes_10k_each (1.49x", proc.stderr)
            self.assertIn("Reported only, not gating", self.step_summary.read_text("utf-8"))

    def test_candidate_outside_the_pushs_packages_is_logged_beside_a_confirmed_one(self):
        packages = [
            {"name": "crate-a", "dir": "crate-a", "path_dependencies": [],
             "bench_targets": ["bench_hot"]},
            {"name": "crate-b", "dir": "crate-b", "path_dependencies": [],
             "bench_targets": ["bench_cold"]},
        ]
        lists = {"crate-a/bench_hot": ["hot/slow"], "crate-b/bench_cold": ["cold/noisy"]}
        with tempfile.TemporaryDirectory() as tmp:
            proc, outputs, report_file, _ = self.run_confirm_cli(
                Path(tmp),
                current_output=(
                    "test hot/slow ... bench: 1,650 ns/iter (+/- 10)\n"
                    "test cold/noisy ... bench: 9,000 ns/iter (+/- 10)\n"
                ),
                baseline_benches=[
                    {"name": "hot/slow", "value": 1000},
                    {"name": "cold/noisy", "value": 1000},
                ],
                head_timings={"hot/slow": [1599, 1600, 1601], "cold/noisy": [9000] * 3},
                base_timings={"hot/slow": [1000] * 3, "cold/noisy": [1000] * 3},
                workspace=(packages, lists),
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual(outputs["candidates"], "2")
            self.assertEqual(outputs["attributable"], "1")
            self.assertEqual(outputs["confirmed_count"], "1")
            report = report_file.read_text(encoding="utf-8")
            self.assertIn("| `hot/slow` |", report)
            self.assertIn(
                "| `cold/noisy` | +800.0% (9.00x) | the push changes no file "
                "`crate-b` is built from |",
                report,
            )
            self.assertNotIn("crate-b/bench_cold", proc.stderr)

    def test_missing_before_sha_and_no_parent_skips_ab_gracefully(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc, outputs, report_file, _ = self.run_confirm_cli(
                Path(tmp),
                current_output="test hot/slow ... bench: 1,650 ns/iter (+/- 10)\n",
                baseline_benches=[{"name": "hot/slow", "value": 1000}],
                head_timings={"hot/slow": [1599, 1600, 1601]},
                base_timings={},
                commits=[{"crate-a/src/lib.rs": "pub fn v() -> u32 { 1 }\n"}],
                base_ref="0" * 40,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual(outputs["confirmed"], "false")
            self.assertFalse(report_file.exists())
            self.assertIn(
                "| `hot/slow` | +65.0% (1.65x) | the push has no earlier commit",
                self.step_summary.read_text("utf-8"),
            )

    def test_every_failed_measurement_is_listed_with_its_reason(self):
        cases = [
            (["build base crate-a/bench_hot"], "60",
             r"building `crate-a/bench_hot` failed on the base \w{8}"),
            (["run head crate-a/bench_hot"], "60", r"`cargo bench` failed on HEAD"),
            (["run base crate-a/bench_hot"], "60",
             r"`cargo bench` failed on the base \w{8}"),
            (["list head crate-a/bench_hot"], "60",
             r"its bench target is unknown: `cargo bench -- --list` failed on HEAD "
             r"for `crate-a/bench_hot`"),
            (["metadata base"], "60",
             r"the base \w{8} could not be set up: `cargo metadata` failed \(exit 101\)"),
            ([], "0", r"the A/B time budget of 0s ran out first"),
        ]
        for fail, budget, reason in cases:
            with self.subTest(fail=fail, budget=budget), tempfile.TemporaryDirectory() as tmp:
                proc, outputs, report_file, _ = self.run_confirm_cli(
                    Path(tmp),
                    current_output="test hot/slow ... bench: 1,650 ns/iter (+/- 10)\n",
                    baseline_benches=[{"name": "hot/slow", "value": 1000}],
                    head_timings={"hot/slow": [1599, 1600, 1601]},
                    base_timings={"hot/slow": [1000] * 3},
                    fail=fail,
                    time_budget_secs=budget,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                self.assertEqual(outputs["measurement_failures"], "1")
                self.assertEqual(outputs["confirmed"], "false")
                self.assertFalse(report_file.exists())
                self.assertRegex(
                    self.step_summary.read_text("utf-8"),
                    r"\| `hot/slow` \| \+65\.0% \(1\.65x\) \| \*\*failed:\*\* " + reason + r" \|",
                )
                self.assertRegex(proc.stderr, r"not measured: hot/slow \(1\.65x\): " + reason)

    def test_benchmark_without_a_result_on_one_side_is_listed(self):
        cases = [
            ({}, {"hot/slow": [1000] * 3}, "1", "printed no result on HEAD"),
            ({"hot/slow": [1599, 1600, 1601]}, {}, "0", "does not have this benchmark"),
            ({"hot/slow": [1599, 1600, 1601]}, {"hot/slow": [0] * 3}, "0", "reads 0 ns/iter"),
        ]
        for head, base, failures, reason in cases:
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as tmp:
                proc, outputs, _, _ = self.run_confirm_cli(
                    Path(tmp),
                    current_output="test hot/slow ... bench: 1,650 ns/iter (+/- 10)\n",
                    baseline_benches=[{"name": "hot/slow", "value": 1000}],
                    head_timings=head,
                    base_timings=base,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                self.assertEqual(outputs["measurement_failures"], failures)
                self.assertIn(reason, self.step_summary.read_text("utf-8"))

    def test_failed_measurement_is_in_the_report_of_a_confirmed_regression(self):
        packages = [
            {"name": "crate-a", "dir": "crate-a", "path_dependencies": [],
             "bench_targets": ["bench_hot", "bench_broken"]},
        ]
        lists = {"crate-a/bench_hot": ["hot/slow"], "crate-a/bench_broken": ["broken"]}
        with tempfile.TemporaryDirectory() as tmp:
            proc, outputs, report_file, _ = self.run_confirm_cli(
                Path(tmp),
                current_output=(
                    "test hot/slow ... bench: 1,650 ns/iter (+/- 10)\n"
                    "test broken ... bench: 2,000 ns/iter (+/- 10)\n"
                ),
                baseline_benches=[
                    {"name": "hot/slow", "value": 1000}, {"name": "broken", "value": 1000},
                ],
                head_timings={"hot/slow": [1599, 1600, 1601]},
                base_timings={"hot/slow": [1000] * 3},
                workspace=(packages, lists),
                fail=["run head crate-a/bench_broken"],
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual(outputs["confirmed_count"], "1")
            self.assertEqual(outputs["measurement_failures"], "1")
            self.assertIn(
                "| `broken` | +100.0% (2.00x) | **failed:** `cargo bench` failed on HEAD |",
                report_file.read_text("utf-8"),
            )

    def test_failure_to_attribute_fails_the_step_and_lists_every_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc, outputs, report_file, _ = self.run_confirm_cli(
                Path(tmp),
                current_output="test hot/slow ... bench: 1,650 ns/iter (+/- 10)\n",
                baseline_benches=[{"name": "hot/slow", "value": 1000}],
                head_timings={},
                base_timings={},
                fail=["metadata head"],
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertEqual(outputs, {})
            self.assertFalse(report_file.exists())
            self.assertIn("fake failure of metadata head", proc.stderr)
            self.assertIn(
                "| `hot/slow` | +65.0% (1.65x) | **failed:** `cargo metadata` failed (exit 101) |",
                self.step_summary.read_text("utf-8"),
            )

    def test_undiffable_push_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = init_repo_with_commits(Path(tmp), [{"crate-a/src/lib.rs": "\n"}])
            with self.assertRaisesRegex(RuntimeError, r"cannot diff ffffffff\.\.HEAD"):
                br.load_attribution(repo, "f" * 40, {"hot/slow"})

    def test_worktree_failure_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = init_repo_with_commits(Path(tmp), [{"crate-a/src/lib.rs": "\n"}])
            with self.assertRaisesRegex(RuntimeError, "git worktree add"):
                br.add_worktree(repo, Path(tmp) / "wt", "f" * 40)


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
if args[:2] == ["issue", "edit"]:
    sys.exit(0)
if args[:2] == ["issue", "view"] and "title" in args:
    print(os.environ["FAKE_ISSUE_TITLE"])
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
        confirmed: str = "true",
        issue_title: str = "Performance regression detected on main (abc1234)",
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
            FAKE_ISSUE_TITLE=issue_title,
            CONFIRMED=confirmed,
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

    def test_report_only_slowdown_is_posted_and_labelled(self):
        full_sha = "a" * 40
        marker = f"<!-- benchmark-report-only-sha:{full_sha} -->"
        with tempfile.TemporaryDirectory() as tmp:
            proc, log, body = self._run_issue_step(
                Path(tmp), full_sha, existing="", confirmed="false"
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("issue create --title Report-only benchmark slowdown", log)
            self.assertIn(marker, body)
            self.assertIn("### Report-only benchmark slowdown (not a confirmed", body)
            self.assertNotIn("revert", body)
        with tempfile.TemporaryDirectory() as tmp:
            proc, log, _ = self._run_issue_step(
                Path(tmp), full_sha, existing="1498", confirmed="false"
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("issue comment 1498", log)
            self.assertNotIn("issue create", log)
            self.assertNotIn("issue edit", log)
        with tempfile.TemporaryDirectory() as tmp:
            proc, log, _ = self._run_issue_step(
                Path(tmp), full_sha, existing="1498", comments=marker, confirmed="false"
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertNotIn("issue comment", log)

    def test_confirmed_regression_retitles_a_report_only_issue(self):
        full_sha = "a" * 40
        with tempfile.TemporaryDirectory() as tmp:
            proc, log, _ = self._run_issue_step(
                Path(tmp),
                full_sha,
                existing="1498",
                comments=f"<!-- benchmark-report-only-sha:{full_sha} -->",
                issue_title="Report-only benchmark slowdown on main (abc1234)",
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("issue comment 1498", log)
            self.assertIn("issue edit 1498 --title Performance regression", log)

    def test_workflow_reads_the_outputs(self):
        wf = (REPO_ROOT / ".github/workflows/benchmark_regression.yaml").read_text("utf-8")

        def condition(step: str) -> str:
            after = wf[wf.index(f"      - name: {step}\n"):]
            return after.split("        if: ", 1)[1].split("\n", 1)[0]

        prefix = "steps.scope.outputs.skip_benchmarks != 'true' && "
        out = "steps.ab_confirm.outputs."
        self.assertEqual(
            condition("Open performance regression issue"),
            f"{prefix}({out}confirmed == 'true' || {out}report_only_count > 0)",
        )
        self.assertEqual(
            condition("Fail on confirmed regression"), f"{prefix}{out}confirmed == 'true'"
        )
        self.assertEqual(
            condition("Fail on candidates that could not be measured"),
            f"{prefix}{out}measurement_failures > 0",
        )


if __name__ == "__main__":
    unittest.main()
