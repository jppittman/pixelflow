#!/usr/bin/env python3
"""Postsubmit benchmark change classifier and same-runner A/B confirmation.

Subcommands:
  classify-changes     Skip benchmark gating on test-only, doc-only, or
                       .github/workflows/ pushes (using the push's `before`
                       SHA when available, with a conservative fallback).
  confirm-regressions  Compare current bencher output against the previous
                       gh-pages baseline, keep the flagged benchmarks this push
                       can have changed, then run a bounded paired HEAD vs
                       base-ref confirmation on the same runner VM for them.

A benchmark is attributed to a push only when the push changes a file its
package is built from: the package, a path dependency of it, or a
workspace-wide build input. The ones in REPORT_ONLY are measured and reported
but never fail the job. Every flagged benchmark that yields no measurement is an
`Unmeasured`, logged and listed in the job summary with the reason.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import enum
import itertools
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time


DEFAULT_THRESHOLD = 1.25
DEFAULT_ROUNDS = 3
DEFAULT_MAX_CANDIDATES = 10
DEFAULT_TIME_BUDGET_SECS = 1200

BENCHER_LINE_RE = re.compile(
    r"^\s*test\s+(?P<name>.+?)\s+\.\.\.\s+bench:\s+"
    r"(?P<value>[0-9][0-9,]*(?:\.[0-9]+)?)\s+ns/iter"
)
CRITERION_LIST_SUFFIX = ": benchmark"

# Root-level files every package is built from. A push that changes one of
# them can move any benchmark.
WORKSPACE_WIDE_FILES = frozenset(
    {"Cargo.toml", "Cargo.lock", "rust-toolchain.toml", "rust-toolchain"}
)
WORKSPACE_WIDE_DIRS = (".cargo",)

# Source text that marks a bench file as timing an OS thread handoff. A scoped
# thread is one too: a run queue started on a scope spawns its workers there.
THREAD_SPAWN_MARKERS = ("thread::spawn", "thread::scope")


@dataclass(frozen=True)
class ReportOnly:
    """Benchmarks that are measured and reported but do not fail the job.

    `name_prefix` narrows the entry to the benchmarks of the target whose names
    start with it; empty means the whole target.
    """

    package: str
    target: str
    name_prefix: str
    reason: str


# The timed region of each of these crosses OS threads, so on a shared hosted
# runner the number is mostly the host's scheduler. Three paired rounds cannot
# separate that from code: run 52241479064 "confirmed" +51% and +28% on two of
# them for a push that changed no file they are built from, and issue #1498
# holds the same two for seven such pushes. They stay measured, and the
# per-round samples are logged, so a statistic that could gate them can be
# calibrated from recorded data. test_benchmark_regression.py fails when a bench
# file that spawns threads is missing here, and when an entry here is dead.
_HOST_SCHEDULER = "times an OS thread handoff, which a shared runner dominates"
REPORT_ONLY = (
    ReportOnly("actor-scheduler", "bench_adversarial", "", _HOST_SCHEDULER),
    ReportOnly("actor-scheduler", "bench_latency", "", _HOST_SCHEDULER),
    ReportOnly(
        "actor-scheduler", "bench_mealy", "pipeline_3_stage/three_threads/", _HOST_SCHEDULER
    ),
    ReportOnly("actor-scheduler", "bench_optimize", "", _HOST_SCHEDULER),
    ReportOnly("actor-scheduler", "bench_optimize_spsc", "", _HOST_SCHEDULER),
    ReportOnly("actor-scheduler", "bench_spsc_vs_mpsc", "", _HOST_SCHEDULER),
    ReportOnly("actor-scheduler", "bench_throughput", "", _HOST_SCHEDULER),
)


@dataclass(frozen=True)
class Candidate:
    name: str
    current_ns: float
    baseline_ns: float
    ratio: float


@dataclass(frozen=True)
class Workspace:
    """What `cargo metadata` says each package is built from.

    `closure` maps a package to the directories, relative to the workspace
    root, of the package and every path dependency it reaches, through normal,
    dev and build dependencies alike: a benchmark links all three.
    """

    closure: dict[str, frozenset[str]]
    bench_targets: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Attribution:
    """What decides whether a flagged benchmark can be this push's doing."""

    workspace: Workspace
    name_to_target: dict[str, tuple[str, str]]
    unlisted: tuple[tuple[str, str], ...]
    """Bench targets whose benchmarks could not be listed."""
    changed: tuple[str, ...]


class Cause(enum.Enum):
    """Why a flagged benchmark has no measurement."""

    EXCLUDED = "the gate has no comparison to make"
    FAILED = "the comparison was due and something broke or ran out of time"


@dataclass(frozen=True)
class Unmeasured:
    candidate: Candidate
    cause: Cause
    reason: str


@dataclass(frozen=True)
class Triage:
    """Every flagged benchmark, in exactly one of the three lists."""

    gated: list[Candidate]
    report_only: list[Candidate]
    unmeasured: list[Unmeasured]


@dataclass(frozen=True)
class AbPlan:
    candidates: list[Candidate]
    name_to_target: dict[str, tuple[str, str]]
    base_commit: str
    rounds: int
    time_budget_secs: float
    threshold: float


@dataclass(frozen=True)
class ConfirmedRegression:
    name: str
    head_median_ns: float
    base_median_ns: float
    paired_ratio: float
    baseline_ratio: float
    rounds_completed: int


def write_github_outputs(outputs: dict[str, str], github_output: str | None) -> None:
    for key, value in outputs.items():
        print(f"{key}={value}")
    if github_output:
        with open(github_output, "a", encoding="utf-8") as fh:
            for key, value in outputs.items():
                fh.write(f"{key}={value}\n")


def is_skippable_path(path: str) -> bool:
    """Return True if a changed path cannot affect runtime or benchmark perf."""
    normalized = path.replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    normalized = normalized.lstrip("/")
    if not normalized:
        return False

    parts = normalized.split("/")
    filename = parts[-1]

    # Documentation anywhere in the tree.
    if parts[0] == "docs" or filename.endswith(".md"):
        return True

    # GitHub Actions workflows.
    if len(parts) >= 3 and parts[0] == ".github" and parts[1] == "workflows":
        return True

    # Test files and test directories (never matches benches/).
    if "tests" in parts[:-1]:
        return True
    if filename == "tests.rs" or filename.endswith(("_test.rs", "_tests.rs")):
        return True
    if parts[0] == "scripts" and (
        filename.startswith("test_") or filename.endswith("_test.py")
    ):
        return True

    return False


def verify_commit(repo_root: Path, ref: str) -> str | None:
    """Resolve `ref` to a commit SHA, or return None if empty/zero/missing."""
    cleaned = ref.strip() if ref else ""
    if not cleaned or set(cleaned) == {"0"}:
        return None
    proc = subprocess.run(
        ["git", "rev-parse", "--verify", f"{cleaned}^{{commit}}"],
        cwd=repo_root,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def resolve_ab_base_commit(
    repo_root: Path, base_ref: str
) -> tuple[str | None, str]:
    """Resolve the base commit for paired A/B confirmation.

    Uses `base_ref` (typically the push's `before` SHA) when available in local
    git history. Falls back to `HEAD~1` only when `base_ref` is missing,
    all-zeros, or not present locally.
    """
    resolved = verify_commit(repo_root, base_ref)
    if resolved is not None:
        return resolved, resolved[:8]

    fallback = verify_commit(repo_root, "HEAD~1")
    if fallback is not None:
        print(
            f"notice: base ref {base_ref!r} unavailable; falling back to HEAD~1 ({fallback[:8]})",
            file=sys.stderr,
        )
        return fallback, fallback[:8]

    print(
        f"base ref {base_ref!r} and fallback HEAD~1 not available; skipping A/B confirmation",
        file=sys.stderr,
    )
    return None, ""


def changed_files(repo_root: Path, base_sha: str, head_sha: str) -> list[str] | None:
    """Paths `base_sha..head_sha` changes, or None when git cannot diff them."""
    proc = subprocess.run(
        ["git", "diff", "--name-only", base_sha, head_sha],
        cwd=repo_root,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def classify_changed_files(
    repo_root: Path, base_ref: str, head_ref: str
) -> tuple[bool, str]:
    """Classify whether `base_ref..head_ref` only touches skippable paths.

    Conservatively returns `skip=False` if `base_ref` (e.g. a push's `before`
    SHA) is empty, all-zeros, or missing from local git history.
    """
    base_sha = verify_commit(repo_root, base_ref)
    if base_sha is None:
        return False, f"base ref {base_ref!r} unavailable; running benchmarks"

    head_sha = verify_commit(repo_root, head_ref)
    if head_sha is None:
        return False, f"head ref {head_ref!r} unavailable; running benchmarks"

    changed = changed_files(repo_root, base_sha, head_sha)
    if changed is None:
        return False, f"cannot diff {base_sha[:8]}..{head_sha[:8]}; running benchmarks"
    if not changed:
        return False, "empty diff; running benchmarks"

    for path in changed:
        if not is_skippable_path(path):
            return False, f"runtime/benchmark-relevant change: {path}"

    return True, f"only test/doc/workflow files changed ({len(changed)} files)"


def parse_bencher_output(text: str) -> dict[str, float]:
    """Parse `cargo bench -- --output-format bencher` output into name -> ns/iter."""
    results: dict[str, float] = {}
    for line in text.splitlines():
        match = BENCHER_LINE_RE.match(line)
        if not match:
            continue
        name = match.group("name").strip()
        value = float(match.group("value").replace(",", ""))
        results[name] = value
    return results


def parse_gh_pages_data_js(raw: str) -> dict:
    """Parse github-action-benchmark's `dev/bench/data.js` payload."""
    if "=" not in raw:
        raise ValueError("data.js does not contain an assignment")
    payload = raw.split("=", 1)[1].strip()
    if payload.endswith(";"):
        payload = payload[:-1].strip()
    return json.loads(payload)


def load_previous_baseline(
    repo_root: Path, gh_pages_ref: str, head_sha: str
) -> tuple[str | None, dict[str, float]]:
    """Load the most recent gh-pages benchmark entry whose commit != head_sha."""
    proc = subprocess.run(
        ["git", "show", f"{gh_pages_ref}:dev/bench/data.js"],
        cwd=repo_root,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return None, {}

    data = parse_gh_pages_data_js(proc.stdout)
    entries_map = data.get("entries") or {}
    if "Benchmark" in entries_map:
        entries = entries_map["Benchmark"]
    elif entries_map:
        entries = next(iter(entries_map.values()))
    else:
        return None, {}

    for entry in reversed(entries):
        commit_id = (entry.get("commit") or {}).get("id", "")
        if head_sha and commit_id == head_sha:
            continue
        benches: dict[str, float] = {}
        for bench in entry.get("benches") or []:
            name = bench.get("name")
            value = bench.get("value")
            if isinstance(name, str) and isinstance(value, (int, float)):
                benches[name] = float(value)
        return commit_id or None, benches

    return None, {}


def find_candidates(
    current: dict[str, float],
    baseline: dict[str, float],
    threshold: float,
    max_candidates: int,
) -> list[Candidate]:
    """Return up to `max_candidates` benchmarks exceeding `threshold` vs baseline."""
    candidates: list[Candidate] = []
    for name, current_ns in current.items():
        baseline_ns = baseline.get(name)
        if baseline_ns is None or baseline_ns <= 0:
            continue
        ratio = current_ns / baseline_ns
        if ratio > threshold:
            candidates.append(
                Candidate(
                    name=name,
                    current_ns=current_ns,
                    baseline_ns=baseline_ns,
                    ratio=ratio,
                )
            )
    candidates.sort(key=lambda c: c.ratio, reverse=True)
    return candidates[:max_candidates]


def relative_dir(directory: Path, root: Path) -> str:
    """`directory` relative to `root`, in the form `git diff` prints paths."""
    return Path(os.path.relpath(directory, root)).as_posix()


def workspace_from_metadata(metadata: dict) -> Workspace:
    """Read package closures and bench targets out of `cargo metadata --no-deps`."""
    root = Path(metadata["workspace_root"])
    own_dir: dict[str, str] = {}
    dep_dirs: dict[str, set[str]] = {}
    bench_targets: list[tuple[str, str]] = []
    for pkg in metadata["packages"]:
        name = pkg["name"]
        own_dir[name] = relative_dir(Path(pkg["manifest_path"]).parent, root)
        dep_dirs[name] = {
            relative_dir(Path(dep["path"]), root)
            for dep in pkg.get("dependencies") or []
            if dep.get("path")
        }
        for target in pkg.get("targets") or []:
            if "bench" in (target.get("kind") or []):
                bench_targets.append((name, target["name"]))

    # A path dependency that is not a workspace member has no entry of its own;
    # its directory still counts, it just reaches nothing further.
    deps_of_dir = {own_dir[name]: dirs for name, dirs in dep_dirs.items()}
    closure: dict[str, frozenset[str]] = {}
    for name, start in own_dir.items():
        seen: set[str] = set()
        frontier = [start]
        while frontier:
            directory = frontier.pop()
            if directory in seen:
                continue
            seen.add(directory)
            frontier.extend(deps_of_dir.get(directory, ()))
        closure[name] = frozenset(seen)
    return Workspace(closure=closure, bench_targets=tuple(bench_targets))


def load_workspace(repo_root: Path) -> Workspace:
    proc = subprocess.run(
        ["cargo", "metadata", "--no-deps", "--format-version", "1"],
        cwd=repo_root,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        print(proc.stderr.strip(), file=sys.stderr)
        raise RuntimeError(f"`cargo metadata` failed (exit {proc.returncode})")
    metadata = json.loads(proc.stdout)
    if not os.path.samefile(metadata["workspace_root"], repo_root):
        raise RuntimeError(
            f"cargo workspace root {metadata['workspace_root']!r} is not the "
            f"repository root {str(repo_root)!r}; changed paths cannot be matched "
            "to package directories"
        )
    return workspace_from_metadata(metadata)


def is_under(path: str, directory: str) -> bool:
    return directory in ("", ".") or path == directory or path.startswith(directory + "/")


def attributable_change(changed: tuple[str, ...], closure: frozenset[str]) -> str | None:
    """The first changed path a benchmark built from `closure` can feel, if any."""
    for path in changed:
        if is_skippable_path(path):
            continue
        if path in WORKSPACE_WIDE_FILES:
            return path
        if any(is_under(path, directory) for directory in WORKSPACE_WIDE_DIRS):
            return path
        if any(is_under(path, directory) for directory in closure):
            return path
    return None


def report_only_reason(candidate: Candidate, target: tuple[str, str]) -> str | None:
    for entry in REPORT_ONLY:
        if (entry.package, entry.target) == target and candidate.name.startswith(
            entry.name_prefix
        ):
            return entry.reason
    return None


def spread_cap(
    candidates: list[Candidate], attribution: Attribution, limit: int
) -> tuple[list[Candidate], list[Candidate]]:
    """Keep `limit` candidates, taking one per bench target in turn.

    Cutting a ratio-sorted list instead gives every slot to whichever target is
    noisiest, and the others are never measured.
    """
    by_target: dict[tuple[str, str], list[Candidate]] = {}
    for cand in sorted(candidates, key=lambda c: c.ratio, reverse=True):
        by_target.setdefault(attribution.name_to_target[cand.name], []).append(cand)
    turns = itertools.zip_longest(*by_target.values())
    in_turn = [cand for turn in turns for cand in turn if cand is not None]
    return in_turn[:limit], in_turn[limit:]


def unmapped(cand: Candidate, unlisted: tuple[tuple[str, str], ...]) -> Unmeasured:
    if not unlisted:
        return Unmeasured(cand, Cause.EXCLUDED, "no cargo bench target lists this name")
    failed = ", ".join(f"`{pkg}/{target}`" for pkg, target in unlisted)
    return Unmeasured(
        cand,
        Cause.FAILED,
        f"its bench target is unknown: `cargo bench -- --list` failed on HEAD for {failed}",
    )


def triage_candidates(
    candidates: list[Candidate], attribution: Attribution, max_candidates: int
) -> Triage:
    """Sort flagged benchmarks into gated, report-only and unmeasured.

    The cap is applied last, to what the push can have changed, and gated
    benchmarks take their slots before report-only ones.
    """
    gated: list[Candidate] = []
    report_only: list[Candidate] = []
    unmeasured: list[Unmeasured] = []
    for cand in candidates:
        target = attribution.name_to_target.get(cand.name)
        if target is None:
            unmeasured.append(unmapped(cand, attribution.unlisted))
            continue
        pkg = target[0]
        cause = attributable_change(attribution.changed, attribution.workspace.closure[pkg])
        if cause is None:
            unmeasured.append(
                Unmeasured(
                    cand,
                    Cause.EXCLUDED,
                    f"the push changes no file `{pkg}` is built from",
                )
            )
            continue
        if report_only_reason(cand, target) is None:
            gated.append(cand)
        else:
            report_only.append(cand)

    gated, over = spread_cap(gated, attribution, max_candidates)
    report_only, over_reported = spread_cap(
        report_only, attribution, max_candidates - len(gated)
    )
    unmeasured.extend(
        Unmeasured(
            cand, Cause.EXCLUDED, f"over the cap of {max_candidates} A/B candidates"
        )
        for cand in over + over_reported
    )
    return Triage(gated=gated, report_only=report_only, unmeasured=unmeasured)


def map_benchmarks_to_targets(
    repo_root: Path,
    needed_names: set[str],
    targets: tuple[tuple[str, str], ...],
) -> tuple[dict[str, tuple[str, str]], tuple[tuple[str, str], ...]]:
    """Map each needed benchmark name to its `(package, bench_target)`.

    The second value is the targets that could not be listed: a name missing
    from the mapping may belong to any of them.
    """
    mapping: dict[str, tuple[str, str]] = {}
    unlisted: list[tuple[str, str]] = []
    remaining = set(needed_names)
    for pkg, target in targets:
        if not remaining:
            break
        proc = subprocess.run(
            ["cargo", "bench", "-p", pkg, "--bench", target, "--", "--list"],
            cwd=repo_root,
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            print(
                f"warning: failed to list benchmarks for {pkg}/{target}: "
                f"{proc.stderr.strip()}",
                file=sys.stderr,
            )
            unlisted.append((pkg, target))
            continue
        for line in proc.stdout.splitlines():
            stripped = line.strip()
            if not stripped.endswith(CRITERION_LIST_SUFFIX):
                continue
            bench_name = stripped[: -len(CRITERION_LIST_SUFFIX)]
            if bench_name in remaining:
                mapping[bench_name] = (pkg, target)
                remaining.remove(bench_name)
    return mapping, tuple(unlisted)


def build_exact_filter_regex(bench_names: list[str]) -> str:
    escaped = [re.escape(name) for name in sorted(bench_names)]
    return f"^({'|'.join(escaped)})$"


def run_filtered_bench(
    cwd: Path,
    pkg: str,
    target: str,
    bench_names: list[str],
    env: dict[str, str] | None = None,
) -> dict[str, float] | None:
    """Results by benchmark name, or None when `cargo bench` failed."""
    regex = build_exact_filter_regex(bench_names)
    proc = subprocess.run(
        [
            "cargo",
            "bench",
            "-p",
            pkg,
            "--bench",
            target,
            "--",
            "--output-format",
            "bencher",
            regex,
        ],
        cwd=cwd,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        print(
            f"warning: cargo bench failed for {pkg}/{target} in {cwd}: "
            f"{proc.stderr.strip()}",
            file=sys.stderr,
        )
        return None
    return parse_bencher_output(proc.stdout)


def format_ns(value: float) -> str:
    if value >= 1000:
        return f"{round(value):,}"
    if value == int(value):
        return f"{int(value)}"
    return f"{value:.1f}"


def render_report_only_markdown(
    reported: list[ConfirmedRegression],
    threshold: float,
    base_label: str,
) -> str:
    """The same table for benchmarks that are reported and do not fail the job."""
    pct = round((threshold - 1.0) * 100)
    table = render_confirmed_markdown(reported, threshold, base_label).split("\n", 2)[2]
    return (
        f"Reported only, not gating: **{len(reported)}** benchmark(s) measured above "
        f"**+{pct}%** on the same runner (`HEAD` vs `{base_label}`). Each "
        f"{_HOST_SCHEDULER}, so this is a reading to look at, not a confirmed "
        "regression:\n\n" + table
    )


def render_unmeasured_markdown(unmeasured: list[Unmeasured]) -> str:
    failed = sum(item.cause is Cause.FAILED for item in unmeasured)
    lines = [
        f"Flagged against `gh-pages` and not measured: **{len(unmeasured)}**, of which "
        f"**{failed}** because the measurement failed:",
        "",
        "| Benchmark | Single-sample vs `gh-pages` | Why not measured |",
        "| --- | ---: | --- |",
    ]
    for item in unmeasured:
        pct = (item.candidate.ratio - 1.0) * 100.0
        prefix = "**failed:** " if item.cause is Cause.FAILED else ""
        lines.append(
            f"| `{item.candidate.name}` | +{pct:.1f}% ({item.candidate.ratio:.2f}x) | "
            f"{prefix}{item.reason} |"
        )
    return "\n".join(lines) + "\n"


def log_unmeasured(unmeasured: list[Unmeasured]) -> None:
    for item in unmeasured:
        print(
            f"not measured: {item.candidate.name} ({item.candidate.ratio:.2f}x): "
            f"{item.reason}",
            file=sys.stderr,
        )


def append_step_summary(path: str, sections: list[str]) -> None:
    if sections and path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write("\n".join(sections))


def render_confirmed_markdown(
    confirmed: list[ConfirmedRegression],
    threshold: float,
    base_label: str = "HEAD~1",
) -> str:
    pct = round((threshold - 1.0) * 100)
    lines = [
        f"Same-runner paired A/B confirmation (`HEAD` vs `{base_label}`) reproduced "
        f"**{len(confirmed)}** regression(s) above **+{pct}%**:",
        "",
        f"| Benchmark | `{base_label}` median (ns/iter) | `HEAD` median (ns/iter) | Geometric change | Rounds | Single-sample vs `gh-pages` |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in confirmed:
        paired_pct = (item.paired_ratio - 1.0) * 100.0
        base_pct = (item.baseline_ratio - 1.0) * 100.0
        lines.append(
            f"| `{item.name}` | {format_ns(item.base_median_ns)} | "
            f"{format_ns(item.head_median_ns)} | +{paired_pct:.1f}% ({item.paired_ratio:.2f}x) | "
            f"{item.rounds_completed} | +{base_pct:.1f}% ({item.baseline_ratio:.2f}x) |"
        )
    return "\n".join(lines) + "\n"


def add_worktree(repo_root: Path, worktree_dir: Path, commit: str) -> None:
    proc = subprocess.run(
        ["git", "worktree", "add", "--detach", str(worktree_dir), commit],
        cwd=repo_root,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        print(proc.stderr.strip(), file=sys.stderr)
        raise RuntimeError(f"`git worktree add` failed (exit {proc.returncode})")


POSTERIOR_CUTOFF = 0.95
HISTORY_PUSHES = 9
PRIOR_DF = 2
PRIOR_LOG_SCALE = math.log1p(0.05)


def student_cdf(x: float, df: int) -> float:
    """Integrate the integer-df Student density without a SciPy dependency.

    With t = sqrt(df) tan(theta), the density is proportional to
    cos(theta) ** (df - 1). Integration by parts reduces it to df 1 or 2.
    """
    if df < 1 or not math.isfinite(x):
        raise ValueError(f"invalid Student t parameters: {x=}, {df=}")
    theta = math.atan(x / math.sqrt(df))
    sine, cosine = math.sin(theta), math.cos(theta)
    if df % 2:
        area = theta / math.pi
        term = sine * cosine / math.pi
        start = 1
    else:
        area = sine / 2
        term = sine * cosine**2 / 4
        start = 2
    for degree in range(start, df, 2):
        area += term
        term *= cosine**2 * (degree + 1) / (degree + 2)
    # Roundoff can put the extreme tails a few ulps outside [0, 1].
    return min(1.0, max(0.0, 0.5 + area))


def slowdown_probability(current: dict, previous: list[dict], threshold: float) -> float:
    """P(current log effect > log threshold) with a flat prior per push.

    The shared variance has a scaled inverse-chi-squared prior. Marginalizing
    each push's own mean leaves only within-push residuals to update it.
    """
    df = PRIOR_DF
    residual = PRIOR_DF * PRIOR_LOG_SCALE**2
    for run in [current, *previous]:
        n, sd = run["n"], run["sd"]
        if not isinstance(n, int) or n < 2 or not math.isfinite(sd) or sd < 0:
            raise ValueError(f"invalid paired summary: {run}")
        df += n - 1
        residual += (n - 1) * sd**2
    scale = math.sqrt(residual / (df * current["n"]))
    return student_cdf((current["mean"] - math.log(threshold)) / scale, df)


def record_history(
    path: Path | None, sha: str, plan: AbPlan, heads: dict, bases: dict,
) -> tuple[list[ConfirmedRegression], str]:
    """Keep one summary per benchmark and commit, including dismissed candidates."""
    if path and not sha:
        raise ValueError("paired history requires --head-sha")
    history = json.loads(path.read_text(encoding="utf-8")) if path and path.exists() else {}
    if not isinstance(history, dict):
        raise ValueError(f"invalid paired history in {path}")
    confirmed = []
    rows = []
    for candidate in plan.candidates:
        name = candidate.name
        samples = heads[name]
        if not samples:
            continue
        target = plan.name_to_target[name]
        key = json.dumps([*target, name])
        runs = history.setdefault(key, [])
        # Reruns replace the original point and cannot borrow future observations.
        index = next((i for i, run in enumerate(runs) if run["head"] == sha), len(runs))
        prior = [run for run in runs[:index] if run["n"] > 1][-HISTORY_PUSHES:]
        logs = [math.log(h / b) for h, b in zip(samples, bases[name], strict=True)]
        current = {
            "head": sha, "base": plan.base_commit, "n": len(logs),
            "mean": statistics.mean(logs),
            "sd": statistics.stdev(logs) if len(logs) > 1 else None,
        }
        runs[index:index + 1] = [current]
        pairs = ", ".join(
            f"{format_ns(h)}/{format_ns(b)}={h / b:.2f}x"
            for h, b in zip(samples, bases[name], strict=True)
        )
        print(f"samples (HEAD/base per round): {name}: {pairs}", file=sys.stderr)
        ratio = math.exp(current["mean"])
        if len(logs) < 2:
            probability_text = "Insufficient pairs"
        else:
            probability = slowdown_probability(current, prior, plan.threshold)
            probability_text = f"{probability:.3%}" if probability < 0.99999 else ">99.999%"
            if probability >= POSTERIOR_CUTOFF:
                confirmed.append(ConfirmedRegression(
                    name=name,
                    head_median_ns=statistics.median(samples),
                    base_median_ns=statistics.median(bases[name]),
                    paired_ratio=ratio,
                    baseline_ratio=candidate.ratio,
                    rounds_completed=len(logs),
                ))
        rows.append(
            f"| `{name}` | {len(logs)} | {len(prior)} | {ratio - 1:+.2%} | {probability_text} |"
        )
    if not rows:
        return [], ""
    confirmed.sort(key=lambda r: r.paired_ratio, reverse=True)
    if path:
        path.write_text(json.dumps(history, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return confirmed, "\n".join([
        "### Bayesian slowdown estimates",
        "",
        f"Report when the posterior probability of a slowdown above {plan.threshold - 1:+.1%} "
        f"reaches {POSTERIOR_CUTOFF:.0%}. The model assumes independent normal log ratios "
        "with stable within-run noise. Earlier pushes inform noise only.",
        "",
        f"| Benchmark | Pairs | Prior pushes | Geometric change | P(slowdown > {plan.threshold - 1:.0%}) |",
        "| --- | ---: | ---: | ---: | ---: |",
        *rows, "",
    ])


def run_paired_confirmation(
    repo_root: Path, plan: AbPlan, history_path: Path | None, head_sha: str
) -> tuple[list[ConfirmedRegression], list[Unmeasured], str]:
    """Run paired HEAD vs `plan.base_commit` benchmarks on the same runner VM.

    Returns the candidates above the threshold and those with no paired sample, plus the history report.
    """
    candidates = plan.candidates
    resolved_base = plan.base_commit
    rounds = plan.rounds
    deadline = time.monotonic() + plan.time_budget_secs

    by_target: dict[tuple[str, str], list[str]] = {}
    for cand in candidates:
        by_target.setdefault(plan.name_to_target[cand.name], []).append(cand.name)

    if rounds < 2:
        raise ValueError("Bayesian confirmation requires at least two rounds")
    if not by_target:
        return [], [], ""

    # Why a benchmark has no paired sample yet; the first reason is kept.
    why: dict[str, tuple[Cause, str]] = {}

    def note(names: list[str], cause: Cause, reason: str) -> None:
        for name in names:
            why.setdefault(name, (cause, reason))

    out_of_time = f"the A/B time budget of {plan.time_budget_secs:g}s ran out first"

    tmp_root = Path(tempfile.mkdtemp(prefix="bench-ab-"))
    worktree_dir = tmp_root / "base-worktree"
    base_target_dir = tmp_root / "base-target"
    base_env = dict(os.environ, CARGO_TARGET_DIR=str(base_target_dir))

    head_samples: dict[str, list[float]] = {c.name: [] for c in candidates}
    base_samples: dict[str, list[float]] = {c.name: [] for c in candidates}

    try:
        # Build each flagged target once on resolved_base.
        available_targets: list[tuple[str, str, list[str]]] = []
        base_targets: tuple[tuple[str, str], ...] = ()
        try:
            add_worktree(repo_root, worktree_dir, resolved_base)
            base_targets = load_workspace(worktree_dir).bench_targets
        except RuntimeError as err:
            note(
                [c.name for c in candidates],
                Cause.FAILED,
                f"the base {resolved_base[:8]} could not be set up: {err}",
            )
            by_target = {}
        for (pkg, target), bench_names in by_target.items():
            if (pkg, target) not in base_targets:
                note(
                    bench_names,
                    Cause.EXCLUDED,
                    f"the base {resolved_base[:8]} has no bench target `{pkg}/{target}`",
                )
                continue
            if time.monotonic() >= deadline:
                note(bench_names, Cause.FAILED, out_of_time)
                continue
            build_proc = subprocess.run(
                ["cargo", "bench", "--no-run", "-p", pkg, "--bench", target],
                cwd=worktree_dir,
                env=base_env,
                text=True,
                capture_output=True,
                check=False,
            )
            if build_proc.returncode != 0:
                print(
                    f"warning: building {pkg}/{target} failed on {resolved_base[:8]}: "
                    f"{build_proc.stderr.strip()}",
                    file=sys.stderr,
                )
                note(
                    bench_names,
                    Cause.FAILED,
                    f"building `{pkg}/{target}` failed on the base {resolved_base[:8]}",
                )
                continue
            available_targets.append((pkg, target, bench_names))

        # Run paired rounds back-to-back on the same runner VM.
        for round_idx in range(1, rounds + 1):
            for pkg, target, bench_names in available_targets:
                if time.monotonic() >= deadline:
                    print(
                        f"time budget reached: no round {round_idx} for {pkg}/{target}",
                        file=sys.stderr,
                    )
                    note(bench_names, Cause.FAILED, out_of_time)
                    continue
                print(
                    f"[A/B round {round_idx}/{rounds}] {pkg}/{target}: {', '.join(bench_names)}",
                    file=sys.stderr,
                )
                head_res = run_filtered_bench(repo_root, pkg, target, bench_names)
                base_res = run_filtered_bench(
                    worktree_dir, pkg, target, bench_names, env=base_env
                )
                if head_res is None:
                    note(bench_names, Cause.FAILED, "`cargo bench` failed on HEAD")
                    continue
                if base_res is None:
                    note(
                        bench_names,
                        Cause.FAILED,
                        f"`cargo bench` failed on the base {resolved_base[:8]}",
                    )
                    continue
                for name in bench_names:
                    if name not in head_res:
                        note([name], Cause.FAILED, "`cargo bench` printed no result on HEAD")
                    elif name not in base_res:
                        note(
                            [name],
                            Cause.EXCLUDED,
                            f"the base {resolved_base[:8]} does not have this benchmark",
                        )
                    elif head_res[name] <= 0:
                        note([name], Cause.FAILED, "HEAD reads 0 ns/iter, no log ratio")
                    elif base_res[name] <= 0:
                        note([name], Cause.EXCLUDED, "the base reads 0 ns/iter, so no ratio")
                    else:
                        head_samples[name].append(head_res[name])
                        base_samples[name].append(base_res[name])
    finally:
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(worktree_dir)],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        shutil.rmtree(tmp_root, ignore_errors=True)

    unmeasured = [Unmeasured(c, *why[c.name]) for c in candidates if not head_samples[c.name]]
    for candidate in candidates:
        if len(head_samples[candidate.name]) == 1:
            unmeasured.append(Unmeasured(
                candidate, Cause.FAILED, "only one valid pair, need at least two"
            ))
    log_unmeasured(unmeasured)
    confirmed, report = record_history(history_path, head_sha, plan, head_samples, base_samples)
    return confirmed, unmeasured, report


def cmd_classify_changes(args: argparse.Namespace) -> int:
    skip, reason = classify_changed_files(Path(args.repo_root), args.base, args.head)
    print(reason, file=sys.stderr)
    write_github_outputs(
        {"skip_benchmarks": "true" if skip else "false"},
        args.github_output,
    )
    return 0


def load_attribution(
    repo_root: Path, base_commit: str, names: set[str]
) -> Attribution:
    changed = changed_files(repo_root, base_commit, "HEAD")
    if changed is None:
        raise RuntimeError(
            f"cannot diff {base_commit[:8]}..HEAD, so no benchmark can be "
            "attributed to this push or cleared of it"
        )
    workspace = load_workspace(repo_root)
    name_to_target, unlisted = map_benchmarks_to_targets(
        repo_root, names, workspace.bench_targets
    )
    return Attribution(
        workspace=workspace,
        name_to_target=name_to_target,
        unlisted=unlisted,
        changed=tuple(changed),
    )


def cmd_confirm_regressions(args: argparse.Namespace) -> int:
    repo_root = Path(args.repo_root)
    output_text = Path(args.current_output).read_text(encoding="utf-8")
    current = parse_bencher_output(output_text)
    if not current:
        print("no benchmark results parsed from current output", file=sys.stderr)
        write_github_outputs(
            {"candidates": "0", "confirmed": "false", "confirmed_count": "0"},
            args.github_output,
        )
        return 0

    baseline_sha, baseline = load_previous_baseline(
        repo_root, args.gh_pages_ref, args.head_sha
    )
    if not baseline:
        print(
            "no previous gh-pages baseline entry found; skipping confirmation",
            file=sys.stderr,
        )
        write_github_outputs(
            {"candidates": "0", "confirmed": "false", "confirmed_count": "0"},
            args.github_output,
        )
        return 0

    all_candidates = find_candidates(
        current, baseline, args.threshold, max_candidates=len(current)
    )
    if not all_candidates:
        print(
            f"no benchmarks exceeded {args.threshold:.2f}x against baseline "
            f"{(baseline_sha or 'unknown')[:8]}",
            file=sys.stderr,
        )
        write_github_outputs(
            {"candidates": "0", "confirmed": "false", "confirmed_count": "0"},
            args.github_output,
        )
        return 0

    resolved_base, base_label = resolve_ab_base_commit(repo_root, args.base_ref)
    if resolved_base is None:
        no_base = [
            Unmeasured(c, Cause.EXCLUDED, "the push has no earlier commit to compare with")
            for c in all_candidates
        ]
        log_unmeasured(no_base)
        append_step_summary(args.step_summary, [render_unmeasured_markdown(no_base)])
        write_github_outputs(
            {
                "candidates": str(len(all_candidates)),
                "confirmed": "false",
                "confirmed_count": "0",
            },
            args.github_output,
        )
        return 0

    try:
        attribution = load_attribution(
            repo_root, resolved_base, {c.name for c in all_candidates}
        )
    except RuntimeError as err:
        unattributed = [Unmeasured(c, Cause.FAILED, str(err)) for c in all_candidates]
        log_unmeasured(unattributed)
        append_step_summary(args.step_summary, [render_unmeasured_markdown(unattributed)])
        raise
    triage = triage_candidates(all_candidates, attribution, args.max_candidates)

    print(
        f"{len(all_candidates)} candidate(s) exceeded {args.threshold:.2f}x vs "
        f"{(baseline_sha or 'unknown')[:8]}: {len(triage.gated)} gated, "
        f"{len(triage.report_only)} report-only, {len(triage.unmeasured)} not to be measured",
        file=sys.stderr,
    )
    log_unmeasured(triage.unmeasured)

    slower, not_sampled, uncertainty = run_paired_confirmation(
        repo_root,
        AbPlan(
            candidates=triage.gated + triage.report_only,
            name_to_target=attribution.name_to_target,
            base_commit=resolved_base,
            rounds=args.rounds,
            time_budget_secs=args.time_budget_secs,
            threshold=args.threshold,
        ),
        args.history,
        args.head_sha,
    )
    unmeasured = triage.unmeasured + not_sampled
    failures = [item for item in unmeasured if item.cause is Cause.FAILED]
    gated_names = {c.name for c in triage.gated}
    confirmed = [r for r in slower if r.name in gated_names]
    reported = [r for r in slower if r.name not in gated_names]

    sections: list[str] = []
    if confirmed:
        sections.append(
            render_confirmed_markdown(confirmed, args.threshold, base_label=base_label)
        )
    if reported:
        sections.append(render_report_only_markdown(reported, args.threshold, base_label))
        for item in reported:
            print(
                f"reported only, not gating: {item.name} "
                f"({item.paired_ratio:.2f}x over {item.rounds_completed} round(s))",
                file=sys.stderr,
            )
    if unmeasured:
        sections.append(render_unmeasured_markdown(unmeasured))

    if uncertainty:
        sections.append(uncertainty)

    if (confirmed or reported) and args.report_out:
        report_path = Path(args.report_out)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("\n".join(sections), encoding="utf-8")
    append_step_summary(args.step_summary, sections)

    if not confirmed:
        print(
            "no gated candidate reached the posterior probability cutoff on the same runner",
            file=sys.stderr,
        )

    write_github_outputs(
        {
            "candidates": str(len(all_candidates)),
            "attributable": str(len(triage.gated) + len(triage.report_only)),
            "confirmed": "true" if confirmed else "false",
            "confirmed_count": str(len(confirmed)),
            "report_only_count": str(len(reported)),
            "measurement_failures": str(len(failures)),
        },
        args.github_output,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    classify = subparsers.add_parser("classify-changes")
    classify.add_argument("--repo-root", default=".")
    classify.add_argument("--base", default="HEAD~1")
    classify.add_argument("--head", default="HEAD")
    classify.add_argument("--github-output", default=os.environ.get("GITHUB_OUTPUT"))
    classify.set_defaults(func=cmd_classify_changes)

    confirm = subparsers.add_parser("confirm-regressions")
    confirm.add_argument("--repo-root", default=".")
    confirm.add_argument("--current-output", required=True)
    confirm.add_argument("--gh-pages-ref", default="origin/gh-pages")
    confirm.add_argument("--head-sha", default=os.environ.get("GITHUB_SHA", ""))
    confirm.add_argument("--base-ref", default="HEAD~1")
    confirm.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    confirm.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    confirm.add_argument("--max-candidates", type=int, default=DEFAULT_MAX_CANDIDATES)
    confirm.add_argument(
        "--time-budget-secs", type=float, default=DEFAULT_TIME_BUDGET_SECS
    )
    confirm.add_argument("--history", type=Path, help="Persistent paired log-ratio summaries")
    confirm.add_argument("--report-out", default="")
    confirm.add_argument(
        "--step-summary", default=os.environ.get("GITHUB_STEP_SUMMARY", "")
    )
    confirm.add_argument("--github-output", default=os.environ.get("GITHUB_OUTPUT"))
    confirm.set_defaults(func=cmd_confirm_regressions)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
