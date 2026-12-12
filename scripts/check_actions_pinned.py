#!/usr/bin/env python3
"""Enforce that every non-local GitHub Actions `uses:` reference is SHA-pinned.

Every external action or reusable workflow referenced in `.github/workflows/*.y*ml`
must be pinned to a full 40-character lowercase hexadecimal commit SHA
(`@[0-9a-f]{40}`), rather than a mutable tag (`@v4`) or branch (`@stable`).
Local reusable workflows and composite actions (`./...`) are exempt.

Usage:
  check_actions_pinned.py [path ...]   scan `.github/workflows/*.y*ml` (or given paths)
  check_actions_pinned.py --self-test  run built-in positive and negative tests
"""
from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"

# Matches a YAML mapping key `uses:` at step or job level (optionally preceded by `- `).
USES_LINE_RE = re.compile(r"^(\s*)(?:-\s+)?uses:\s*(.+?)\s*$")
# Matches a YAML block scalar header such as `run: |`, `settings: |-`, `body: >+2`.
BLOCK_SCALAR_RE = re.compile(r"^(\s*)[^#\n]*:\s*[|>][+-]?\d*\s*(?:#.*)?$")
# Full 40-char lowercase hexadecimal commit SHA.
PINNED_REF_RE = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")


def parse_uses_value(raw: str) -> str:
    """Extract the action reference from the RHS of a YAML `uses:` line."""
    raw = raw.strip()
    if not raw:
        return ""
    if raw[0] in ("'", '"'):
        quote = raw[0]
        end = raw.find(quote, 1)
        if end != -1:
            return raw[1:end].strip()
        return raw[1:].strip()
    # Unquoted value: strip trailing `# comment` preceded by whitespace.
    comment_idx = raw.find(" #")
    if comment_idx != -1:
        raw = raw[:comment_idx]
    return raw.strip()


def scan_text(text: str, display_path: str) -> tuple[int, list[str]]:
    """Scan a workflow file's text and return (checked_count, violation_messages)."""
    checked = 0
    violations: list[str] = []
    block_indent: int | None = None

    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.lstrip(" ")
        indent = len(line) - len(stripped)

        if block_indent is not None:
            if not stripped or indent > block_indent:
                continue
            block_indent = None

        if not stripped or stripped.startswith("#"):
            continue

        if BLOCK_SCALAR_RE.match(line):
            block_indent = indent
            continue

        m = USES_LINE_RE.match(line)
        if not m:
            continue

        ref = parse_uses_value(m.group(2))
        if not ref:
            violations.append(
                f"FAIL: {display_path}:{lineno} has empty `uses:` value"
            )
            continue

        if ref.startswith("./"):
            continue

        checked += 1
        if not PINNED_REF_RE.match(ref):
            violations.append(
                f"FAIL: {display_path}:{lineno} uses unpinned action `{ref}`\n"
                f"      Pin to a full 40-character commit SHA (@[0-9a-f]{{40}}) with a\n"
                f"      trailing `# ratchet:<owner>/<repo>@<tag>` version comment."
            )

    return checked, violations


def iter_workflow_files(args: list[str]) -> list[Path]:
    if not args:
        return sorted(
            p for p in WORKFLOWS_DIR.iterdir()
            if p.is_file() and p.suffix in (".yml", ".yaml")
        )
    paths: list[Path] = []
    for arg in args:
        p = Path(arg)
        if p.is_dir():
            paths.extend(
                sorted(
                    child for child in p.iterdir()
                    if child.is_file() and child.suffix in (".yml", ".yaml")
                )
            )
        else:
            paths.append(p)
    return paths


def run_self_test() -> int:
    valid_yaml = """\
name: Valid
jobs:
  call-local:
    uses: './.github/workflows/reusable.yml'
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@11d5960a326750d5838078e36cf38b85af677262 # ratchet:actions/checkout@v4
      - name: Quoted
        uses: 'google-github-actions/run-gemini-cli@f77273f4c914e4bf38440cf36a0369cb64a37489' # ratchet:google-github-actions/run-gemini-cli@v0
      - name: Local composite
        uses: ./actions/local-step
      # uses: actions/checkout@v4 (comment must be ignored)
      - name: Block scalar
        run: |
          echo "uses: actions/checkout@v4"
          uses: dtolnay/rust-toolchain@stable
"""
    checked, violations = scan_text(valid_yaml, "valid.yaml")
    assert checked == 2, f"expected 2 checked external refs, got {checked}"
    assert not violations, f"unexpected violations on valid workflow: {violations}"

    invalid_cases = [
        ("tag", "      - uses: benchmark-action/github-action-benchmark@v1\n"),
        ("branch", "        uses: dtolnay/rust-toolchain@stable\n"),
        ("quoted_tag", "        uses: 'google-github-actions/run-gemini-cli@v0' # ratchet:exclude\n"),
        ("short_sha", "      - uses: actions/checkout@11d5960a3267\n"),
        ("uppercase_sha", "      - uses: actions/checkout@11D5960A326750D5838078E36CF38B85AF677262\n"),
        ("no_ref", "      - uses: actions/checkout\n"),
    ]
    for name, snippet in invalid_cases:
        _, v = scan_text(snippet, f"{name}.yaml")
        assert len(v) == 1, f"case {name}: expected 1 violation, got {v}"

    with tempfile.TemporaryDirectory() as tmp:
        bad_file = Path(tmp) / "bad.yaml"
        bad_file.write_text("steps:\n  - uses: actions/checkout@v4\n", encoding="utf-8")
        assert scan_files([bad_file], quiet=True) == 1

    print("OK: check_actions_pinned.py self-test passed")
    return 0


def scan_files(paths: list[Path], quiet: bool = False) -> int:
    total_checked = 0
    all_violations: list[str] = []

    for path in paths:
        try:
            display = str(path.resolve().relative_to(REPO_ROOT))
        except ValueError:
            display = str(path)
        text = path.read_text(encoding="utf-8")
        checked, violations = scan_text(text, display)
        total_checked += checked
        all_violations.extend(violations)

    if all_violations:
        if not quiet:
            for msg in all_violations:
                print(msg, file=sys.stderr)
        return 1

    if not quiet:
        print(
            f"OK: {total_checked} external GitHub Action references across "
            f"{len(paths)} workflow files are pinned to 40-char commit SHAs"
        )
    return 0


def main(argv: list[str]) -> int:
    if argv == ["--self-test"]:
        return run_self_test()
    paths = iter_workflow_files(argv)
    if not paths:
        print("FAIL: no workflow files found to scan", file=sys.stderr)
        return 1
    return scan_files(paths)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
