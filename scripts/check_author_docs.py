#!/usr/bin/env python3
"""The documents an author learns the engine from may name only what exists.

The kernel-author skill listed `warp::chromatic`, `GlyphCache` and
`CachedText`, none of which the tree has, and `AGENTS.md` cited glyph files
under a directory they had left. `scripts/check-doc-paths.sh` passed
throughout: it does not read the skills, it reads `.rs` paths only, and it
accepts a path whose basename exists anywhere.

This check reads the agent instructions, the skills, `docs/MODULES.md` and the
graphics README, and fails on two things:

1. A path. A backticked token or a link target that contains a `/` and ends in
   a file extension or a `/` must be a tracked path: from the repository root,
   from the document's own directory, or as a suffix of a tracked path that
   starts on a component boundary. A basename match is not enough.

2. A name, in the kernel-author skill only. `module::item` and
   `module::{a, b}` must be public items of that `pixelflow-graphics` module.
   `Type::item` must be defined in a file that defines or implements `Type`,
   for the types the skill teaches.

Prose that says the thing is gone ("deleted", "retired", "there is no") in
the same paragraph is correct, and is skipped, as in check-doc-paths.sh.

Names are checked by reading source text, not by compiling. A snippet that
names real items in a way that does not type-check still passes; compiling the
skill's snippets is the stronger check and is not this one.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INSTRUCTIONS = ["AGENTS.md", "CLAUDE.md", "GEMINI.md", "docs/MODULES.md", "pixelflow-graphics/README.md"]
SKILL_ROOTS = [".agents/skills", ".claude/skills"]
AUTHOR_SKILL = ".agents/skills/pixelflow-kernel-author"

# The crates a kernel author may depend on, plus `pixelflow-ir`, which holds
# what they re-export (`Kernel`, `Uniform`). The `kernel!` front end is left
# out on purpose: its sources define the example types of its own tests and
# docs (`Pulse`, `P`), which a skill snippet is free to reuse as placeholders.
AUTHOR_CRATES = [
    "pixelflow-graphics/src",
    "pixelflow-core/src",
    "pixelflow-runtime/src",
    "pixelflow-ir/src",
    "pixelflow-svg/src",
]
GRAPHICS = ROOT / "pixelflow-graphics" / "src"

PATH_EXTENSIONS = (
    "rs", "md", "sh", "py", "toml", "txt", "json", "yaml", "yml", "pf", "js", "mjs",
    "metal", "wgsl", "bazel", "bzl", "lock", "ttf", "svg", "html", "css",
)
PATH_TOKEN = re.compile(r"^[A-Za-z0-9_.][A-Za-z0-9_./-]*$")
DECLARES_ABSENCE = re.compile(
    r"delet|remov|retir|\bgone\b|no longer|never exist|used to |replaced by|absorbed|renamed"
    r"|supersed|dropped|split into|moved to|collapsed into|folded into|is not in the tree"
    r"|there is no|does not exist|not a concept",
    re.IGNORECASE,
)
BASELINE = ROOT / "scripts" / "author_docs_baseline.txt"


def fail_loudly(message: str) -> None:
    print(f"check_author_docs: {message}", file=sys.stderr)
    sys.exit(2)


def tracked_paths() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    if out.returncode != 0:
        fail_loudly(f"git ls-files failed: {out.stderr.strip()}")
    return [line for line in out.stdout.splitlines() if (ROOT / line).exists()]


def documents(tracked: list[str]) -> list[str]:
    docs = [d for d in INSTRUCTIONS if (ROOT / d).is_file()]
    missing = sorted(set(INSTRUCTIONS) - set(docs))
    if missing:
        fail_loudly(f"a document this check reads is gone: {', '.join(missing)}; update INSTRUCTIONS")
    docs += [p for p in tracked if p.endswith(".md") and any(p.startswith(r + "/") for r in SKILL_ROOTS)]
    return sorted(set(docs))


def read_baseline() -> set[tuple[str, str]]:
    if not BASELINE.is_file():
        return set()
    pairs = set()
    for line in BASELINE.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        doc, sep, name = line.partition("\t")
        if not sep:
            fail_loudly(f"{BASELINE.name}: expected `<doc><TAB><name>`, got {line!r}")
        pairs.add((doc, name))
    return pairs


class Tree:
    """Tracked files and directories, with component-boundary suffix lookup."""

    def __init__(self, tracked: list[str]) -> None:
        self.entries: set[str] = set(tracked)
        for path in tracked:
            parts = path.split("/")
            for i in range(1, len(parts)):
                self.entries.add("/".join(parts[:i]))
        self.suffixes: set[str] = set()
        for entry in self.entries:
            parts = entry.split("/")
            for i in range(len(parts)):
                self.suffixes.add("/".join(parts[i:]))

    def has(self, path: str, doc: str) -> bool:
        path = path.rstrip("/")
        while path.startswith("./"):
            path = path[2:]
        if path in self.suffixes:
            return True
        relative = (ROOT / doc).parent / path
        try:
            return relative.resolve().is_relative_to(ROOT) and relative.exists()
        except OSError:
            return False


def path_candidates(line: str) -> list[str]:
    spans = re.findall(r"`([^`\s]+)`", line)
    spans += [t.split("#")[0] for t in re.findall(r"\]\(([^)\s]+)\)", line)]
    found = []
    for span in spans:
        token = span.split(":")[0] if re.search(r":\d", span) else span
        if "://" in span or "/" not in token or not PATH_TOKEN.match(token):
            continue
        if "*" in token or "<" in token or "::" in span:
            continue
        if token.endswith("/") or token.rsplit(".", 1)[-1] in PATH_EXTENSIONS:
            found.append(token)
    return found


def says_absent(lines: list[str], index: int) -> bool:
    window = lines[max(0, index - 2): index + 3]
    return any(DECLARES_ABSENCE.search(text) for text in window)


# --- names ------------------------------------------------------------------

DEFINITION = r"\b(?:fn|struct|enum|trait|const|type|static|mod|macro_rules!)\s+{name}\b"


def source_files(roots: list[str]) -> dict[Path, str]:
    files = {}
    for root in roots:
        base = ROOT / root
        if not base.is_dir():
            fail_loudly(f"author crate source is gone: {root}; update AUTHOR_CRATES")
        for path in base.rglob("*.rs"):
            if "tests" in path.relative_to(base).parts or path.name == "tests.rs":
                continue
            files[path] = path.read_text(errors="replace")
    return files


class Names:
    def __init__(self) -> None:
        self.sources = source_files(AUTHOR_CRATES)
        self.type_files: dict[str, list[str]] = {}

    def module_text(self, module: str) -> str | None:
        single, directory = GRAPHICS / f"{module}.rs", GRAPHICS / module
        texts = [text for path, text in self.sources.items()
                 if path == single or directory in path.parents]
        return "\n".join(texts) if texts else None

    def module_has(self, module: str, item: str) -> bool:
        text = self.module_text(module)
        if text is None:
            return False
        if re.search(r"\bpub(?:\([a-z]+\))?\s+(?:const\s+)?" + DEFINITION.format(name=re.escape(item))[2:], text):
            return True
        # A re-export, or a `kernel!` entry (`pub fn item` inside the macro is
        # caught above; a re-export names the item in a `pub use`).
        return bool(re.search(r"\bpub use [^;]*\b" + re.escape(item) + r"\b", text))

    def files_of(self, type_name: str) -> list[str]:
        if type_name not in self.type_files:
            owner = re.compile(
                r"\b(?:struct|enum|trait)\s+" + re.escape(type_name) + r"\b"
                r"|\bimpl(?:<[^>]*>)?\s+(?:[A-Za-z_:<>, ]+\s+for\s+)?" + re.escape(type_name) + r"\b"
            )
            self.type_files[type_name] = [t for t in self.sources.values() if owner.search(t)]
        return self.type_files[type_name]

    def type_has(self, type_name: str, item: str) -> bool | None:
        """None when `type_name` is not a type of the author crates."""
        files = self.files_of(type_name)
        if not files:
            return None
        member = re.compile(
            DEFINITION.format(name=re.escape(item))
            + r"|^\s*" + re.escape(item) + r"\s*(?:[,({=]|$)"  # enum variant
            , re.MULTILINE,
        )
        return any(member.search(text) for text in files)


QUALIFIED = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)::(\{[^`]*\}|[A-Za-z_][A-Za-z0-9_]*)")
# Heads that are the language's own or a placeholder in a signature template.
NOT_OURS = {"f32", "i32", "u32", "usize", "std", "core", "Self", "Duration", "Arc"}


def qualified_names(line: str) -> list[tuple[str, str]]:
    pairs = []
    for span in re.findall(r"`([^`]+)`", line):
        for head, rest in QUALIFIED.findall(span):
            if head in NOT_OURS or len(head) == 1:
                continue
            rest = re.sub(r"\([^)]*\)", "", rest)
            # `a::{B::{c, d}, e}`: the nested head is checked by its own match.
            rest = re.sub(r"[A-Za-z_][A-Za-z0-9_]*::\{[^}]*\}", "", rest)
            for item in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", rest):
                pairs.append((head, item))
    return pairs


def main() -> int:
    tracked = tracked_paths()
    tree = Tree(tracked)
    names = Names()
    baseline = read_baseline()
    used_baseline: set[tuple[str, str]] = set()
    failures: list[str] = []
    paths_checked = names_checked = 0
    docs = documents(tracked)

    def report(doc: str, number: int, name: str, why: str) -> None:
        if (doc, name) in baseline:
            used_baseline.add((doc, name))
            return
        failures.append(f"FAIL: {doc}:{number} names `{name}`, {why}")

    for doc in docs:
        lines = (ROOT / doc).read_text().splitlines()
        check_names = doc.startswith(AUTHOR_SKILL + "/")
        for index, line in enumerate(lines):
            for path in path_candidates(line):
                paths_checked += 1
                if not tree.has(path, doc) and not says_absent(lines, index):
                    report(doc, index + 1, path, "which is not a path in the tree")
            if not check_names:
                continue
            for head, item in qualified_names(line):
                if names.module_text(head) is not None and head[0].islower():
                    names_checked += 1
                    if not names.module_has(head, item) and names.type_has(item, item) is None \
                            and not says_absent(lines, index):
                        report(doc, index + 1, f"{head}::{item}", f"which `pixelflow-graphics` `{head}` does not export")
                    continue
                known = names.type_has(head, item)
                if known is None or not head[0].isupper():
                    continue
                names_checked += 1
                if not known and not says_absent(lines, index):
                    report(doc, index + 1, f"{head}::{item}", f"which no file defining `{head}` defines")

    stale = sorted(baseline - used_baseline)
    for doc, name in stale:
        failures.append(f"FAIL: scripts/{BASELINE.name} lists `{name}` for {doc}, which no longer fails; delete the line")

    if failures:
        print("\n".join(failures), file=sys.stderr)
        print(
            "\nFix the document: update the name, or say on that line that the thing is gone.\n"
            "The code is the source of truth; these documents teach it.",
            file=sys.stderr,
        )
        return 1
    print(f"OK: {paths_checked} paths and {names_checked} names across {len(docs)} author documents resolve")
    return 0


if __name__ == "__main__":
    sys.exit(main())
