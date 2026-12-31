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

2. A name, in the kernel-author skill only:
   - `module::item` and `module::{a, b}` must be public items of that
     `pixelflow-graphics` module. A type that exists in some other module does
     not count.
   - `Type::item` must be defined in a file that defines or implements `Type`.
     A `Type` that no author crate defines fails, unless one of the skill's own
     code samples declares it.
   - A bare CamelCase name must occur somewhere in the author crates or in one
     of the skill's code samples.

A line that itself says the thing is gone ("deleted", "retired", "there is
no") is correct prose and is skipped. The line, not the paragraph: a wider
window let a dead name stand next to the sentence that buried another one.

Names are checked by reading source text, not by compiling. A snippet that
names real items in a way that does not type-check still passes; compiling the
skill's snippets is the stronger check and is not this one.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import baseline_ratchet as ratchet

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
    return bool(DECLARES_ABSENCE.search(lines[index]))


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


FENCE = re.compile(r"^\s*```")
SAMPLE_DECLARATION = re.compile(
    r"\b(?:struct|enum|trait|type|fn|const|use [A-Za-z0-9_:{}, ]*\bas)\s+([A-Za-z_][A-Za-z0-9_]*)"
)
WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def split_fences(text: str) -> tuple[list[tuple[int, str]], str]:
    """Prose lines with their 1-based numbers, and the fenced code as one text."""
    prose, code, fenced = [], [], False
    for number, line in enumerate(text.splitlines(), 1):
        if FENCE.match(line):
            fenced = not fenced
            continue
        if fenced:
            code.append(line)
        else:
            prose.append((number, line))
    return prose, "\n".join(code)


def sample_declarations(code: str) -> set[str]:
    """Names the skill's own code samples declare, and the `Args` struct each
    entry generates (`pub fn band` gives `BandArgs`)."""
    declared = set(SAMPLE_DECLARATION.findall(code))
    for entry in re.findall(r"\bfn\s+([a-z_][a-z0-9_]*)", code):
        declared.add("".join(part.capitalize() for part in entry.split("_")) + "Args")
    return declared


class Names:
    def __init__(self, declared_in_samples: set[str]) -> None:
        self.sources = source_files(AUTHOR_CRATES)
        self.type_files: dict[str, list[str]] = {}
        self.declared_in_samples = declared_in_samples
        self.words: set[str] = set()
        for text in self.sources.values():
            self.words.update(WORD.findall(text))

    def known_bare(self, name: str) -> bool:
        return name in self.words or name in self.declared_in_samples or name in NOT_OURS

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
        """None when no author crate defines `type_name`."""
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
# A CamelCase word: an identifier, not a mnemonic (`FRECPE`) or a constant.
CAMEL = re.compile(r"(?<![A-Za-z0-9_:.<])([A-Z][a-z][A-Za-z0-9]*)(?![A-Za-z0-9_]|::)")
# Names that are Rust's, the standard library's, the `kernel!` language's own
# vocabulary, or a placeholder in a signature template. Everything else a
# skill names must be found in source or declared by one of its samples.
NOT_OURS = {
    "f32", "i32", "u32", "usize", "std", "core", "Self", "Duration", "Arc",
    "Vec", "Box", "Result", "Option", "Some", "None", "Into", "From", "Fn", "Copy",
    # `kernel!` surface types and the template words the reference uses for them.
    "Real", "Count", "Record", "LibraryField", "Entry", "Args", "UpperCamelCaseEntry",
    # Prose in backticks: IEEE and hardware vocabulary, file formats.
    "NaN", "Schlick", "Beer", "Lambert", "Stokes", "Gauss", "Legendre", "Snell", "Householder",
}


def qualified_names(line: str) -> list[tuple[str, str]]:
    pairs = []
    for span in re.findall(r"`([^`]+)`", line):
        for head, rest in QUALIFIED.findall(span):
            if head in NOT_OURS or len(head) == 1:
                continue
            rest = re.sub(r"\([^)]*\)", "", rest)
            # `a::{B::{c, d}, B::e, f}`: a nested head is an item of `a`, and
            # what follows it is checked by its own match.
            rest = re.sub(r"([A-Za-z_][A-Za-z0-9_]*)::(?:\{[^}]*\}|[A-Za-z_][A-Za-z0-9_]*)", r"\1", rest)
            for item in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", rest):
                pairs.append((head, item))
    return pairs


def bare_names(line: str) -> list[str]:
    names = []
    for span in re.findall(r"`([^`]+)`", line):
        names += CAMEL.findall(re.sub(r'"[^"]*"', "", span))  # not a string literal's text
    return names


def main() -> int:
    tracked = tracked_paths()
    tree = Tree(tracked)
    docs = documents(tracked)
    skill_docs = [d for d in docs if d.startswith(AUTHOR_SKILL + "/")]
    if not skill_docs:
        fail_loudly(f"no document under {AUTHOR_SKILL}; update AUTHOR_SKILL")
    declared: set[str] = set()
    for doc in skill_docs:
        declared |= sample_declarations(split_fences((ROOT / doc).read_text())[1])
    names = Names(declared)
    baseline = read_baseline()
    used_baseline: set[tuple[str, str]] = set()
    failures: list[str] = []
    paths_checked = names_checked = 0

    def report(doc: str, number: int, name: str, why: str) -> None:
        if (doc, name) in baseline:
            used_baseline.add((doc, name))
            return
        failures.append(f"FAIL: {doc}:{number} names `{name}`, {why}")

    for doc in docs:
        text = (ROOT / doc).read_text()
        lines = text.splitlines()
        check_names = doc.startswith(AUTHOR_SKILL + "/")
        prose_numbers = {number - 1 for number, _ in split_fences(text)[0]}
        fenced = set(range(len(lines))) - prose_numbers
        for index, line in enumerate(lines):
            for path in path_candidates(line):
                paths_checked += 1
                if not tree.has(path, doc) and not says_absent(lines, index):
                    report(doc, index + 1, path, "which is not a path in the tree")
            if not check_names or index in fenced:
                continue
            absent = says_absent(lines, index)
            for head, item in qualified_names(line):
                if head[0].islower():
                    if names.module_text(head) is None:
                        continue  # a crate path, `std`, or a nested module
                    names_checked += 1
                    if not names.module_has(head, item) and not absent:
                        report(doc, index + 1, f"{head}::{item}", f"which `pixelflow-graphics` `{head}` does not export")
                    continue
                if head in names.declared_in_samples:
                    continue
                names_checked += 1
                known = names.type_has(head, item)
                if absent:
                    continue
                if known is None:
                    report(doc, index + 1, f"{head}::{item}", f"but no author crate defines `{head}`")
                elif not known:
                    report(doc, index + 1, f"{head}::{item}", f"which no file defining `{head}` defines")
            for name in bare_names(line):
                names_checked += 1
                if not names.known_bare(name) and not absent:
                    report(doc, index + 1, name, "which no author crate and no sample in the skill mentions")

    stale = sorted(baseline - used_baseline)
    for doc, name in stale:
        failures.append(f"FAIL: scripts/{BASELINE.name} lists `{name}` for {doc}, which no longer fails; delete the line")

    # The baseline only shrinks: a line the merge base does not have fails too.
    grown = ratchet.report_growth(ROOT, BASELINE, "\t") if BASELINE.is_file() else 0

    if failures:
        print("\n".join(failures), file=sys.stderr)
        print(
            "\nFix the document: update the name, or say on that line that the thing is gone.\n"
            "The code is the source of truth; these documents teach it.",
            file=sys.stderr,
        )
        return 1
    if grown:
        return 1
    print(f"OK: {paths_checked} paths and {names_checked} names across {len(docs)} author documents resolve")
    return 0


if __name__ == "__main__":
    sys.exit(main())
