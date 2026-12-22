#!/usr/bin/env python3
"""Postsubmit benchmark change classifier and same-runner A/B confirmation.

Subcommands:
  classify-changes     Skip benchmark gating on test-only, doc-only, or
                       .github/workflows/ pushes (using the push's `before`
                       SHA when available, with a conservative fallback).
  confirm-regressions  Compare current bencher output against the previous
                       gh-pages baseline, then run a bounded paired HEAD vs
                       base-ref confirmation on the same runner VM for flagged
                       benchmark targets.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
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


@dataclass(frozen=True)
class Candidate:
    name: str
    current_ns: float
    baseline_ns: float
    ratio: float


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

    proc = subprocess.run(
        ["git", "diff", "--name-only", base_sha, head_sha],
        cwd=repo_root,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return False, f"cannot diff {base_sha[:8]}..{head_sha[:8]}; running benchmarks"

    changed = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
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


def discover_bench_targets(repo_root: Path) -> list[tuple[str, str]]:
    """Return `(package_name, bench_target_name)` pairs from `cargo metadata`."""
    proc = subprocess.run(
        ["cargo", "metadata", "--no-deps", "--format-version", "1"],
        cwd=repo_root,
        text=True,
        capture_output=True,
        check=True,
    )
    metadata = json.loads(proc.stdout)
    targets: list[tuple[str, str]] = []
    for pkg in metadata.get("packages") or []:
        pkg_name = pkg["name"]
        for target in pkg.get("targets") or []:
            if "bench" in (target.get("kind") or []):
                targets.append((pkg_name, target["name"]))
    return targets


def map_benchmarks_to_targets(
    repo_root: Path,
    needed_names: set[str],
    targets: list[tuple[str, str]],
) -> dict[str, tuple[str, str]]:
    """Map each needed benchmark name to its `(package, bench_target)`."""
    mapping: dict[str, tuple[str, str]] = {}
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
            continue
        for line in proc.stdout.splitlines():
            stripped = line.strip()
            if not stripped.endswith(CRITERION_LIST_SUFFIX):
                continue
            bench_name = stripped[: -len(CRITERION_LIST_SUFFIX)]
            if bench_name in remaining:
                mapping[bench_name] = (pkg, target)
                remaining.remove(bench_name)
    return mapping


def build_exact_filter_regex(bench_names: list[str]) -> str:
    escaped = [re.escape(name) for name in sorted(bench_names)]
    return f"^({'|'.join(escaped)})$"


def run_filtered_bench(
    cwd: Path,
    pkg: str,
    target: str,
    bench_names: list[str],
    env: dict[str, str] | None = None,
) -> dict[str, float]:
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
        return {}
    return parse_bencher_output(proc.stdout)


def evaluate_paired_samples(
    candidates: list[Candidate],
    head_samples: dict[str, list[float]],
    base_samples: dict[str, list[float]],
    threshold: float,
) -> list[ConfirmedRegression]:
    """Return confirmed regressions where paired median exceeds `threshold`."""
    confirmed: list[ConfirmedRegression] = []
    for cand in candidates:
        heads = head_samples.get(cand.name) or []
        bases = base_samples.get(cand.name) or []
        n_pairs = min(len(heads), len(bases))
        if n_pairs == 0:
            continue
        head_med = statistics.median(heads[:n_pairs])
        base_med = statistics.median(bases[:n_pairs])
        if base_med <= 0:
            continue
        paired_ratio = head_med / base_med
        if paired_ratio > threshold:
            confirmed.append(
                ConfirmedRegression(
                    name=cand.name,
                    head_median_ns=head_med,
                    base_median_ns=base_med,
                    paired_ratio=paired_ratio,
                    baseline_ratio=cand.ratio,
                    rounds_completed=n_pairs,
                )
            )
    confirmed.sort(key=lambda r: r.paired_ratio, reverse=True)
    return confirmed


def format_ns(value: float) -> str:
    if value >= 1000:
        return f"{round(value):,}"
    if value == int(value):
        return f"{int(value)}"
    return f"{value:.1f}"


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
        f"| Benchmark | `{base_label}` median (ns/iter) | `HEAD` median (ns/iter) | Paired change | Rounds | Single-sample vs `gh-pages` |",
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


def run_paired_confirmation(
    repo_root: Path,
    candidates: list[Candidate],
    base_ref: str,
    rounds: int,
    time_budget_secs: float,
    threshold: float,
) -> list[ConfirmedRegression]:
    """Run paired HEAD vs base_ref benchmarks on the same runner VM."""
    resolved_base, _ = resolve_ab_base_commit(repo_root, base_ref)
    if resolved_base is None:
        return []

    deadline = time.monotonic() + time_budget_secs
    targets = discover_bench_targets(repo_root)
    needed_names = {c.name for c in candidates}
    name_to_target = map_benchmarks_to_targets(repo_root, needed_names, targets)

    by_target: dict[tuple[str, str], list[str]] = {}
    for cand in candidates:
        target_key = name_to_target.get(cand.name)
        if target_key is None:
            print(
                f"warning: could not map candidate benchmark {cand.name!r} to a cargo bench target",
                file=sys.stderr,
            )
            continue
        by_target.setdefault(target_key, []).append(cand.name)

    if not by_target:
        return []

    tmp_root = Path(tempfile.mkdtemp(prefix="bench-ab-"))
    worktree_dir = tmp_root / "base-worktree"
    base_target_dir = tmp_root / "base-target"
    base_env = dict(os.environ, CARGO_TARGET_DIR=str(base_target_dir))

    head_samples: dict[str, list[float]] = {c.name: [] for c in candidates}
    base_samples: dict[str, list[float]] = {c.name: [] for c in candidates}

    try:
        subprocess.run(
            ["git", "worktree", "add", "--detach", str(worktree_dir), resolved_base],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        )

        # Build each flagged target once on resolved_base; skip targets newly added in HEAD.
        available_targets: list[tuple[str, str, list[str]]] = []
        for (pkg, target), bench_names in by_target.items():
            if time.monotonic() >= deadline:
                print("time budget reached during base build; stopping", file=sys.stderr)
                break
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
                    f"notice: target {pkg}/{target} unavailable on {resolved_base[:8]}; skipping",
                    file=sys.stderr,
                )
                continue
            available_targets.append((pkg, target, bench_names))

        # Run paired rounds back-to-back on the same runner VM.
        for round_idx in range(1, rounds + 1):
            if time.monotonic() >= deadline:
                print(
                    f"time budget reached before round {round_idx}; evaluating collected samples",
                    file=sys.stderr,
                )
                break
            for pkg, target, bench_names in available_targets:
                if time.monotonic() >= deadline:
                    print(
                        f"time budget reached during round {round_idx}; stopping",
                        file=sys.stderr,
                    )
                    break
                print(
                    f"[A/B round {round_idx}/{rounds}] {pkg}/{target}: {', '.join(bench_names)}",
                    file=sys.stderr,
                )
                head_res = run_filtered_bench(repo_root, pkg, target, bench_names)
                base_res = run_filtered_bench(
                    worktree_dir, pkg, target, bench_names, env=base_env
                )
                for name in bench_names:
                    if name in head_res and name in base_res:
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

    return evaluate_paired_samples(candidates, head_samples, base_samples, threshold)


def cmd_classify_changes(args: argparse.Namespace) -> int:
    skip, reason = classify_changed_files(Path(args.repo_root), args.base, args.head)
    print(reason, file=sys.stderr)
    write_github_outputs(
        {"skip_benchmarks": "true" if skip else "false"},
        args.github_output,
    )
    return 0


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

    capped_candidates = all_candidates[: args.max_candidates]
    if len(all_candidates) > len(capped_candidates):
        print(
            f"{len(all_candidates)} candidate(s) exceeded {args.threshold:.2f}x; "
            f"capping A/B confirmation to top {len(capped_candidates)}",
            file=sys.stderr,
        )
    else:
        print(
            f"{len(capped_candidates)} candidate(s) exceeded {args.threshold:.2f}x "
            f"vs {(baseline_sha or 'unknown')[:8]}; running same-runner A/B confirmation",
            file=sys.stderr,
        )

    resolved_base, base_label = resolve_ab_base_commit(repo_root, args.base_ref)
    if resolved_base is None:
        confirmed: list[ConfirmedRegression] = []
    else:
        confirmed = run_paired_confirmation(
            repo_root=repo_root,
            candidates=capped_candidates,
            base_ref=resolved_base,
            rounds=args.rounds,
            time_budget_secs=args.time_budget_secs,
            threshold=args.threshold,
        )

    if confirmed and args.report_out:
        report_path = Path(args.report_out)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            render_confirmed_markdown(
                confirmed, args.threshold, base_label=base_label or "HEAD~1"
            ),
            encoding="utf-8",
        )

    if not confirmed:
        print(
            "same-runner A/B confirmation dismissed all candidates as within threshold",
            file=sys.stderr,
        )

    write_github_outputs(
        {
            "candidates": str(len(all_candidates)),
            "confirmed": "true" if confirmed else "false",
            "confirmed_count": str(len(confirmed)),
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
    confirm.add_argument("--report-out", default="")
    confirm.add_argument("--github-output", default=os.environ.get("GITHUB_OUTPUT"))
    confirm.set_defaults(func=cmd_confirm_regressions)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
