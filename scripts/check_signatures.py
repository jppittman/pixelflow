#!/usr/bin/env python3
"""Hold function signatures, and doc examples, to the style rules.

clippy enforces what it can: no bool parameters, no lint suppressed without a
reason, and a hard limit on the argument count. What it cannot see is how that
limit is dodged, or how close to it everything sits. These rules are the rest
(docs/process/STYLE.md, "Functions and APIs"):

  arguments   a function takes 4 or more parameters, not counting `self`. A
              parameter that destructures a tuple counts once for each part:
              `(id, what): (NumberId, &str)` is two parameters with their names
              hidden from the caller and from clippy. (An array pattern counts
              once: `[x, y]: [f32; 2]` is usually a point. When its parts
              cannot stand for each other it is the same dodge, and only a
              reader can tell.)
  like        3 or more adjacent parameters share a type, so a call that swaps
              two of them still compiles.
  doctest     a doc example is fenced ```ignore. Rustdoc never compiles it, so
              it goes on describing an API after the API is gone. Let it run,
              or tag it ```text if it is not Rust.

The first two read non-test code: `tests/`, `benches/`, `examples/` and
`#[cfg(test)]` modules are skipped. `extern` functions, defined or declared,
have a foreign signature and are skipped too.

`signature_baseline.txt` lists what was there before the rule. A violation it
does not list fails, and so does a line in it that is no longer true, so the
list only shrinks: `--update-baseline` drops fixed lines and never adds one.
A line the merge base does not have fails too (baseline_ratchet.py), so one
cannot be added by hand either. When git reports the whole file as renamed,
its lines are edited by hand to the new path; a function moved into another
file is fixed instead.
"""
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import baseline_ratchet as ratchet

ROOT = Path(__file__).resolve().parent.parent
BASELINE = Path(__file__).resolve().parent / "signature_baseline.txt"
HEADER = """\
# Signatures that predate scripts/check_signatures.py: path, function, rule.
# This list only shrinks. Fix one, then drop its line with
# `python3 scripts/check_signatures.py --update-baseline`.
"""

# Printed under a new `arguments` or `like` failure. The cheap way past either
# rule is a struct named after the function, which hides the clump and names
# nothing.
DENOTE = """
Parameters that travel together are usually one thing nobody has named. Before
grouping them, say what that thing is: a struct that only shortens the list is
the same clump with a lid on.
  docs/DENOTATION.md                              what already has a name here
  .claude/skills/denotational-design/SKILL.md     how to find the missing one"""

MAX_ARGUMENTS = 3
MAX_LIKE = 2

IGNORED_FENCE = re.compile(r"^\s*//[/!]\s*```[\w,\s]*\bignore\b")
FN = re.compile(r"\bfn\s+(\w+)\s*(<)?")
SELF = re.compile(r"(&\s*('\w+\s+)?)?(mut\s+)?self(\s*:.*)?", re.S)
TEST_MOD = re.compile(r"#\[cfg\(test\)\]\s*(?:#\[[^\]]*\]\s*)*(?:pub(?:\([^)]*\))?\s+)?mod\s+\w+\s*\{")
# Read after `blank`, so the ABI between the keyword and the brace is spaces.
EXTERN_BLOCK = re.compile(r"\bextern\s*\{")
TEST_PATH = re.compile(r"(^|/)(tests|benches|examples)/|(^|/|_)tests?\.rs$")
LITERAL = re.compile(
    r"""//[^\n]*"""
    r"""|/\*.*?\*/"""
    r"""|(?<!\w)b?r(?P<hash>\#*)".*?"(?P=hash)"""
    r'''|"(?:\\.|[^"\\])*"'''
    r"""|'(?:\\[^']*|[^\\'])'""",
    re.S,
)


def blank(text):
    """`text` with comments and literals as spaces, and lines unmoved."""
    return LITERAL.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), text)


def closing(text, start, pair):
    """The index after the bracket matching the one just before `start`."""
    depth = 1
    for i in range(start, len(text)):
        if text[i] == pair[0]:
            depth += 1
        elif text[i] == pair[1] and not (pair == "<>" and text[i - 1] in "-="):
            depth -= 1
        if depth == 0:
            return i + 1
    return len(text)


def without_blocks(opening, text):
    """`text` with every block that `opening` starts as spaces."""
    while m := opening.search(text):
        end = closing(text, m.end(), "{}")
        text = text[: m.start()] + re.sub(r"[^\n]", " ", text[m.start() : end]) + text[end:]
    return text


def split_parameters(text):
    parts, depth, start = [], 0, 0
    for i, c in enumerate(text):
        if c in "([{<":
            depth += 1
        elif c in ")]}" or (c == ">" and text[i - 1] not in "-="):
            depth -= 1
        elif c == "," and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return [re.sub(r"#\[[^\]]*\]", "", p).strip() for p in parts if p.strip()]


def longest_run(types):
    best = run = 0
    previous = None
    for t in types:
        run = run + 1 if t == previous else 1
        previous = t
        best = max(best, run)
    return best


def parts(pattern):
    """How many parameters one pattern stands for."""
    pattern = pattern.lstrip("&").strip()
    return len(split_parameters(pattern[1:-1])) if pattern.startswith("(") else 1


def signature_rules(parameters):
    """The rules one parameter list breaks."""
    if parameters and SELF.fullmatch(parameters[0]):
        parameters = parameters[1:]
    # A macro fragment (`$x`) is not a parameter this can read.
    pairs = [re.split(r":(?!:)", p, maxsplit=1) for p in parameters if re.search(r":(?!:)", p)]
    types = [re.sub(r"'\w+\s*", "", " ".join(t.split())) for _, t in pairs]
    count = sum(parts(name.strip()) for name, _ in pairs)
    if count > MAX_ARGUMENTS:
        yield "arguments"
    if longest_run(types) > MAX_LIKE:
        yield "like"


def violations(path, source):
    """Every `(line, name, rule)` in one file."""
    for number, line in enumerate(source.splitlines(), 1):
        if IGNORED_FENCE.match(line):
            yield number, "-", "doctest"
    if TEST_PATH.search(path):
        return
    text = without_blocks(EXTERN_BLOCK, without_blocks(TEST_MOD, blank(source)))
    for m in FN.finditer(text):
        at = closing(text, m.end(), "<>") if m[2] else m.end()
        opening = re.compile(r"\s*\(").match(text, at)
        # `extern "C"`: the literal is blanked by now, the keyword is not.
        before = text[text.rfind("\n", 0, m.start()) + 1 : m.start()]
        if not opening or re.search(r"\bextern\b", before):
            continue
        end = closing(text, opening.end(), "()")
        line = text.count("\n", 0, m.start()) + 1
        for rule in signature_rules(split_parameters(text[opening.end() : end - 1])):
            yield line, m[1], rule


def tracked_sources(root):
    listed = subprocess.run(
        ["git", "ls-files", "*.rs"], cwd=root, check=True, capture_output=True, text=True
    )
    return [p for p in listed.stdout.splitlines() if (root / p).is_file()]


def read_baseline(text):
    return ratchet.entries(text)


def main(argv):
    found = {}
    for path in tracked_sources(ROOT):
        for line, name, rule in violations(path, (ROOT / path).read_text(encoding="utf-8")):
            found.setdefault(f"{path} {name} {rule}", []).append(line)
    now = Counter({key: len(lines) for key, lines in found.items()})
    baseline = read_baseline(BASELINE.read_text(encoding="utf-8")) if BASELINE.exists() else Counter()

    if "--update-baseline" in argv:
        kept = sorted((now & baseline).elements())
        BASELINE.write_text(HEADER + "".join(f"{k}\n" for k in kept), encoding="utf-8")
        print(f"baseline: {sum(baseline.values())} -> {len(kept)}")
        baseline = Counter(kept)

    new, fixed = now - baseline, baseline - now
    for key in sorted(new):
        path, name, rule = key.rsplit(" ", 2)
        where = ", ".join(f"{path}:{line}" for line in found[key])
        print(f"FAIL [{rule}] {name}: {where}")
    for key in sorted(fixed):
        print(f"FAIL [fixed] {key}: drop it from the baseline (--update-baseline)")
    if any(key.endswith((" arguments", " like")) for key in new):
        print(DENOTE)
    grown = ratchet.report_growth(ROOT, BASELINE, " ")
    if new or fixed or grown:
        print("\nThe rules, and what to do instead, are in scripts/check_signatures.py.")
        return 1
    rules = Counter(key.rsplit(" ", 1)[1] for key in baseline.elements())
    print(f"OK: no new signature violations ({dict(sorted(rules.items()))} still to fix)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
