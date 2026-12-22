#!/usr/bin/env python3
"""Check module coverage, note structure and the local links in the module map.

The contract is docs/process/2026-10-15-intent-lives-with-the-module.md.
Review still decides whether each claim agrees with the code.
"""
from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from functools import cache
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())
INDEX = ROOT / "docs/MODULES.md"
AUDIT = ROOT / "docs/COMPILER_PATHS.md"
HEADINGS = ["## Owns", "## Never", "## Contract", "## Enforced by", "## Behind", "## Decided in"]
PATH_TOKEN = re.compile(r"`([A-Za-z0-9_][A-Za-z0-9_./-]*\.(?:rs|sh|py|json|md|ya?ml|toml|txt))`")
MAX_LINES = 80

# Inline Markdown destinations. Labels may start on an earlier line.
LINK = re.compile(r"""\]\(\s*(<[^>]+>|[^)]*?)(?:\s+["'][^"']*["'])?\s*\)""")
LINE_RANGE = re.compile(r"L(\d+)(?:-L?(\d+))?")
DEATH = re.compile(
    r"delet|remov|retir|\bgone\b|no longer|never exist|used to |replaced by|absorbed|renamed|"
    r"supersed|dropped|split into|moved to|collapsed into|folded into|is not in the tree|"
    r"does not exist|nothing declares|nonexistent|missing",
    re.I,
)


def members() -> set[Path]:
    manifest = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    crates = {ROOT} if "package" in manifest else set()
    for member in manifest["workspace"].get("members", []):
        matches = set(ROOT.glob(f"{member}/Cargo.toml"))
        if not matches:
            sys.exit(f"FAIL: workspace member {member!r} has no Cargo.toml")
        crates.update(path.parent for path in matches)
    if not crates:
        sys.exit("FAIL: no workspace members in Cargo.toml")
    return crates


def repository_files() -> set[Path]:
    """Include new modules before staging, without walking ignored build trees."""
    out = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT, text=True,
    )
    return {ROOT / name for name in out.split("\0") if name}


def prose(lines: list[str]):
    """Keep source line numbers while skipping fenced code examples."""
    fence = None
    for n, line in enumerate(lines, 1):
        marker = line.lstrip()[:3]
        if marker in ("```", "~~~"):
            if fence is None:
                fence = marker
            elif marker == fence:
                fence = None
        elif fence is None:
            yield n, line


@cache
def anchors(path: Path) -> set[str]:
    """GitHub-style slugs for the ATX headings used by our docs."""
    names = set()
    for _, line in prose(path.read_text(encoding="utf-8").splitlines()):
        heading = re.match(r"^ {0,3}#{1,6}\s+(.+)", line)
        if not heading:
            continue
        title = re.sub(r"\s+#+$", "", heading[1].strip())
        slug = re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
        name = slug
        i = 1
        while name in names:
            name = f"{slug}-{i}"
            i += 1
        names.add(name)
    return names


def valid_fragment(path: Path, fragment: str) -> bool:
    if not path.is_file():
        return False
    span = LINE_RANGE.fullmatch(fragment)
    if span:
        start, end = int(span[1]), int(span[2] or span[1])
        return 1 <= start <= end <= len(path.read_bytes().splitlines())
    return path.suffix == ".md" and fragment in anchors(path)


def links(source: Path, lines: list[str], failures: list[str]) -> set[Path]:
    """Resolve each local link against its document, never by basename."""
    targets = set()
    for n, line in prose(lines):
        for href in LINK.findall(re.sub(r"`[^`]*`", "", line)):
            url = urlsplit(href.removeprefix("<").removesuffix(">"))
            if url.scheme or url.netloc:
                continue
            path = (source.parent / unquote(url.path)).resolve() if url.path else source
            here = f"{source.relative_to(ROOT)}:{n}"
            if not path.is_relative_to(ROOT) or not path.exists():
                failures.append(f"{here}: no local target for {href!r}")
            elif url.fragment and not valid_fragment(path, unquote(url.fragment)):
                failures.append(f"{here}: invalid heading or line reference {href!r}")
            else:
                targets.add(path)
    return targets


def check(intent: Path, names: set[str], failures: list[str]) -> set[Path]:
    rel = intent.relative_to(ROOT)
    text = intent.read_text(encoding="utf-8")
    lines = text.splitlines()
    if len(lines) > MAX_LINES:
        failures.append(f"{rel}: {len(lines)} lines; the template asks for a page (≤ {MAX_LINES})")
    if "**Is.**" not in text:
        failures.append(f"{rel}: no `**Is.**` sentence")
    positions = []
    for h in HEADINGS:
        found = [i for i, line in enumerate(lines) if line.strip() == h]
        if len(found) != 1:
            failures.append(f"{rel}: heading `{h}` appears {len(found)} times (want exactly 1)")
            continue
        positions.append(found[0])
    if positions != sorted(positions):
        failures.append(f"{rel}: headings out of template order")
    for n, line in enumerate(lines, 1):
        for token in PATH_TOKEN.findall(line):
            # Only bare names can refer to a file elsewhere in the tree.
            if token in names or (ROOT / token).exists() or (intent.parent / token).exists():
                continue
            # Nearby prose may describe a removed or proposed file.
            window = " ".join(lines[max(0, n - 3) : n + 2])
            if not DEATH.search(window):
                failures.append(f"{rel}:{n}: names `{token}`, which is not in the tree")
    return links(intent, lines, failures)


def main() -> int:
    files = repository_files()
    names = {path.name for path in files}
    modules = {path.parent for path in files if path.name == "mod.rs"}
    crates = members()
    directories = crates | modules
    failures: list[str] = []
    for page in (INDEX, AUDIT):
        if not page.is_file():
            sys.exit(f"FAIL: missing {page.relative_to(ROOT)}")
    indexed = links(INDEX, INDEX.read_text(encoding="utf-8").splitlines(), failures)
    audit = links(AUDIT, AUDIT.read_text(encoding="utf-8").splitlines(), failures)
    if AUDIT not in indexed or INDEX not in audit:
        failures.append("docs/MODULES.md and docs/COMPILER_PATHS.md must link to each other")

    for directory in sorted(directories):
        intent = directory / "intent.md"
        rel = intent.relative_to(ROOT)
        if not intent.is_file():
            failures.append(f"{rel}: missing module intent")
            continue
        if intent not in indexed:
            failures.append(f"docs/MODULES.md: missing link to {rel}")
        targets = check(intent, names, failures)
        required = [INDEX]
        if directory in modules:
            required.append(directory / "mod.rs")
            parent = next((p for p in directory.parents if p in directories), None)
            if parent is not None:
                required.append(parent / "intent.md")
        for target in required:
            if target not in targets:
                failures.append(f"{rel}: missing link to {target.relative_to(ROOT)}")

    for failure in failures:
        print(f"FAIL: {failure}", file=sys.stderr)
    if failures:
        print(f"\n{len(failures)} problem(s) across {len(directories)} required notes", file=sys.stderr)
        return 1
    print(f"OK: {len(crates)} crates, {len(modules)} mod.rs files, {len(directories)} notes. "
          "Structure, module map, compiler audit and local links checked.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
