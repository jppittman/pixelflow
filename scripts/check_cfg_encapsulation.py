#!/usr/bin/env python3
"""Enforce platform-cfg encapsulation.

The rule (docs/process/STYLE.md, "Platform cfg is encapsulation, not
sprinkle"): a *platform-predicate* `#[cfg(...)]`, `#[cfg_attr(...)]`, or
`cfg!(...)` (target_os, target_arch, target_family, target_feature,
target_pointer_width, target_endian, windows, unix, or a bare arch/os name like
aarch64/x86_64/wasm32/macos/linux) may only appear in one of three shapes:

  1. `#![cfg(...)]` -- an inner attribute. Rust only accepts these at the top
     of a file or block, so by construction they always gate a *whole* file
     or module, never a fragment of one.
  2. `#[cfg(...)]` directly above a `mod foo;` or `mod foo { ... }` item --
     gates a whole file (or whole inline submodule), wherever that mod item
     lives.
  3. `#[cfg(...)]` directly above a single-line item (ends in `;`, no `{`) --
     but only inside a file named `mod.rs`. This is the dispatch/re-export
     idiom (`#[cfg(aarch64)] pub use native::Foo as PlatformFoo;`) that
     selects a platform implementation without leaking the predicate into
     the implementation itself.

Anything else -- a platform `#[cfg(...)]` on a fn, struct, impl, field, const,
enum variant, or multi-line item; any platform `#[cfg_attr(...)]` /
`#![cfg_attr(...)]`; or any platform `cfg!(...)` expression -- means
platform-specific behavior is threaded through a file that is supposed to be
platform-agnostic, rather than being encapsulated in its own file (or selected
once, at the seam, in mod.rs). That is exactly the shape this check exists to
catch: not a style nit, but the difference between "the platform split is a
file boundary" and "the platform split is grep -r cfg".

A line may opt out with a trailing `// cfg-encapsulation: <reason>` comment,
for a documented, reviewed exception.

This check is baselined: `cfg_encapsulation_baseline.txt` (next to this
script) lists every violation that predates the rule. Those are grandfathered
-- they still print, but don't fail the build -- while anything NOT in the
baseline fails it. That turns the rule into a backstop against new violations
today, without demanding an audit-and-fix of every old one as the price of
adding it.

The baseline only shrinks, and three failures hold it to that:

  new     a violation the baseline does not list (counted: a second copy of a
          listed one is new).
  dead    a baseline line that matches nothing in the tree any more. It would
          pre-approve the next violation spelled the same way, so it has to
          go: `--update-baseline` drops dead lines and never adds one.
  grown   a baseline line the merge base does not have (baseline_ratchet.py).
          When git reports the whole file as renamed, its lines are edited
          by hand to the new path; a violation moved into another file is
          fixed instead.
"""
import re
import sys
from collections import Counter
from pathlib import Path

import baseline_ratchet as ratchet

REPO_ROOT = Path(__file__).resolve().parent.parent
BASELINE_PATH = Path(__file__).resolve().parent / "cfg_encapsulation_baseline.txt"

PLATFORM_PREDICATE = re.compile(
    r"\b("
    r"target_os|target_arch|target_family|target_feature|"
    r"target_pointer_width|target_endian|"
    r"windows|unix|macos|linux|aarch64|x86_64|wasm32"
    r")\b"
)

CFG_ATTR = re.compile(r"^\s*#\[\s*cfg\((.*)\)\s*\]\s*(.*)$")
CFG_START = re.compile(r"^\s*#\[\s*cfg\s*\(")
CFG_INNER_ATTR = re.compile(r"^\s*#!\[\s*cfg\((.*)\)\s*\]")
CFG_ATTR_START = re.compile(r"^\s*#(!)?\[\s*cfg_attr\s*\(")
CFG_MACRO_START = re.compile(r"\bcfg!\s*\(")
MOD_ITEM = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+[A-Za-z_][A-Za-z0-9_]*\s*[;{]")
OTHER_ATTR_OR_COMMENT = re.compile(r"^\s*(#\[.*\]|//.*|/\*.*\*/)?\s*$")
OPT_OUT = re.compile(r"//\s*cfg-encapsulation:")

EXCLUDE_DIRS = {"target", "target.noindex", ".git"}


def iter_rust_files():
    for path in REPO_ROOT.rglob("*.rs"):
        if any(part in EXCLUDE_DIRS for part in path.parts):
            continue
        yield path


def mask_comments_and_strings(lines):
    """Return lines of equal length with comments and string/char interiors replaced by spaces."""
    masked = []
    block_depth = 0
    for line in lines:
        out = []
        i = 0
        n = len(line)
        while i < n:
            if block_depth > 0:
                if i + 1 < n and line[i : i + 2] == "/*":
                    block_depth += 1
                    out.append("  ")
                    i += 2
                elif i + 1 < n and line[i : i + 2] == "*/":
                    block_depth -= 1
                    out.append("  ")
                    i += 2
                else:
                    out.append(" ")
                    i += 1
            elif i + 1 < n and line[i : i + 2] == "//":
                out.append(" " * (n - i))
                break
            elif i + 1 < n and line[i : i + 2] == "/*":
                block_depth = 1
                out.append("  ")
                i += 2
            elif line[i] == "'":
                # Handle char literals such as '"' or '\"' without confusing lifetimes.
                if i + 2 < n and line[i + 1] == "\\":
                    j = i + 2
                    if j < n:
                        j += 1
                    while j < n and line[j] != "'":
                        j += 1
                    if j < n and line[j] == "'":
                        out.append("'" + " " * (j - i - 1) + "'")
                        i = j + 1
                        continue
                elif i + 2 < n and line[i + 2] == "'":
                    out.append("' '")
                    i += 3
                    continue
                out.append("'")
                i += 1
            elif line[i] == '"':
                out.append('"')
                i += 1
                while i < n:
                    if line[i] == "\\" and i + 1 < n:
                        out.append("  ")
                        i += 2
                    elif line[i] == '"':
                        out.append('"')
                        i += 1
                        break
                    else:
                        out.append(" ")
                        i += 1
            else:
                out.append(line[i])
                i += 1
        masked.append("".join(out))
    return masked


def collect_balanced_parens(masked_lines, start_idx, open_col):
    """Collect text inside balanced `(...)` starting at `(start_idx, open_col)`.

    Returns `(inner_text, end_idx, end_col)` where `end_col` is the index of
    the matching `)`, or `(inner_text, last_idx, -1)` if unbalanced.
    """
    depth = 0
    chunks = []
    for idx in range(start_idx, len(masked_lines)):
        line = masked_lines[idx]
        col = open_col if idx == start_idx else 0
        for i in range(col, len(line)):
            ch = line[i]
            if ch == "(":
                if depth > 0:
                    chunks.append(ch)
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return "".join(chunks), idx, i
                chunks.append(ch)
            elif depth > 0:
                chunks.append(ch)
        if depth > 0:
            chunks.append(" ")
    return "".join(chunks), len(masked_lines) - 1, -1


def first_top_level_arg(text):
    """Return the first comma-separated argument at parenthesis depth 0."""
    depth = 0
    for i, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            return text[:i]
    return text


def next_item_line(lines, idx):
    """First line after `idx` that isn't blank, a comment, or another attribute."""
    i = idx + 1
    while i < len(lines) and OTHER_ATTR_OR_COMMENT.match(lines[i]):
        i += 1
    return lines[i] if i < len(lines) else None


def has_opt_out(lines, start_idx, end_idx):
    return any(OPT_OUT.search(lines[i]) for i in range(start_idx, end_idx + 1))


def check_file(path):
    violations = []
    is_mod_rs = path.name == "mod.rs"
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return violations
    lines = text.splitlines()
    masked_lines = mask_comments_and_strings(lines)

    for idx, line in enumerate(lines):
        if OPT_OUT.search(line):
            continue

        inner = CFG_INNER_ATTR.match(line)
        if inner:
            # Inner attributes are syntactically whole-file/whole-block --
            # always compliant regardless of predicate.
            continue

        # 1. `#[cfg(...)]` (single-line or multi-line).
        m = CFG_ATTR.match(line)
        if m:
            predicate, trailing = m.group(1), m.group(2).strip()
            end_idx = idx
            if not PLATFORM_PREDICATE.search(predicate):
                continue

            # `#[cfg(unix)] mod foo;` puts the item on the same line as the
            # attribute -- a real Rust shape, not just the "attribute on its own
            # line, item below" one this checker started out only recognizing.
            if trailing and not trailing.startswith("//"):
                item = trailing
            else:
                item = next_item_line(lines, end_idx)
            if item is None:
                violations.append((path, idx + 1, line.strip(), "cfg at end of file, no item follows"))
                continue

            if MOD_ITEM.match(item):
                continue  # whole-file/whole-module gate, allowed anywhere

            stripped = item.strip()
            if is_mod_rs and stripped.endswith(";") and "{" not in stripped:
                continue  # single-line dispatch item, allowed in mod.rs

            violations.append((path, idx + 1, line.strip(), stripped))
            continue

        m_cfg_multi = CFG_START.match(masked_lines[idx])
        if m_cfg_multi:
            open_col = m_cfg_multi.end() - 1
            predicate, end_idx, end_col = collect_balanced_parens(masked_lines, idx, open_col)
            if not has_opt_out(lines, idx, end_idx) and PLATFORM_PREDICATE.search(predicate):
                after = lines[end_idx][end_col + 1 :] if end_col >= 0 else ""
                bracket = after.find("]")
                trailing = after[bracket + 1 :].strip() if bracket >= 0 else ""
                if trailing and not trailing.startswith("//"):
                    item = trailing
                else:
                    item = next_item_line(lines, end_idx)
                if item is None:
                    violations.append((path, idx + 1, line.strip(), "cfg at end of file, no item follows"))
                elif not MOD_ITEM.match(item):
                    stripped = item.strip()
                    if not (is_mod_rs and stripped.endswith(";") and "{" not in stripped):
                        violations.append((path, idx + 1, line.strip(), stripped))
            continue

        # 2. `#[cfg_attr(...)]` / `#![cfg_attr(...)]` (single-line or multi-line).
        m_cfg_attr = CFG_ATTR_START.match(masked_lines[idx])
        if m_cfg_attr:
            is_inner = m_cfg_attr.group(1) is not None
            open_col = m_cfg_attr.end() - 1
            args_text, end_idx, end_col = collect_balanced_parens(masked_lines, idx, open_col)
            predicate = first_top_level_arg(args_text)
            if not has_opt_out(lines, idx, end_idx) and PLATFORM_PREDICATE.search(predicate):
                if is_inner:
                    item = "inner cfg_attr"
                else:
                    after = lines[end_idx][end_col + 1 :] if end_col >= 0 else ""
                    bracket = after.find("]")
                    trailing = after[bracket + 1 :].strip() if bracket >= 0 else ""
                    if trailing and not trailing.startswith("//"):
                        item = trailing
                    else:
                        item = next_item_line(lines, end_idx) or "cfg_attr at end of file, no item follows"
                violations.append((path, idx + 1, line.strip(), item.strip()))
            continue

        # 3. `cfg!(...)` macro invocations (single-line or multi-line).
        for m_macro in CFG_MACRO_START.finditer(masked_lines[idx]):
            open_col = m_macro.end() - 1
            predicate, end_idx, _ = collect_balanced_parens(masked_lines, idx, open_col)
            if not has_opt_out(lines, idx, end_idx) and PLATFORM_PREDICATE.search(predicate):
                violations.append((path, idx + 1, line.strip(), "cfg!(...)"))
                break

    return violations


def baseline_key(path, cfg_line, item):
    """Identity used for baseline matching -- NOT line number, which shifts
    with unrelated edits to the file and would make every violation "new"
    the moment a line above it changes."""
    return f"{path.relative_to(REPO_ROOT)}\t{cfg_line}\t{item}"


def load_baseline():
    if not BASELINE_PATH.exists():
        return Counter()
    return ratchet.entries(BASELINE_PATH.read_text(encoding="utf-8"))


def write_baseline(keys):
    header = (
        "# Grandfathered platform-cfg-encapsulation violations -- see\n"
        "# check_cfg_encapsulation.py's module docstring. This list only shrinks:\n"
        "# fix one, then drop its line with\n"
        "# `python3 scripts/check_cfg_encapsulation.py --update-baseline`.\n"
        "# Format: <path>\\t<cfg line>\\t<item line>\n"
    )
    BASELINE_PATH.write_text(header + "".join(f"{key}\n" for key in sorted(keys)), encoding="utf-8")


def main():
    argv = sys.argv[1:]

    all_violations = []
    for path in sorted(iter_rust_files()):
        all_violations.extend(check_file(path))

    now = Counter(baseline_key(p, c, i) for p, _, c, i in all_violations)
    baseline = load_baseline()

    if "--update-baseline" in argv:
        kept = list((now & baseline).elements())
        write_baseline(kept)
        print(f"baseline: {sum(baseline.values())} -> {len(kept)}")
        baseline = Counter(kept)

    rel = lambda p: p.relative_to(REPO_ROOT)
    allowance = Counter(baseline)
    new_violations = []
    grandfathered = 0

    for path, lineno, cfg_line, item in all_violations:
        key = baseline_key(path, cfg_line, item)
        if allowance[key] > 0:
            allowance[key] -= 1
            grandfathered += 1
            continue
        new_violations.append((path, lineno, cfg_line, item))
        print(
            f"::error file={rel(path)},line={lineno}::platform cfg does not gate a whole "
            f"file/mod, and this is not a single-line dispatch item in mod.rs: "
            f"`{cfg_line}` above `{item}`. Move the platform-specific code into its own "
            f"file gated by `#[cfg(...)] mod ...;` (or `#![cfg(...)]` at the top of that "
            f"file), and select it with a single-line item in mod.rs -- or add "
            f"`// cfg-encapsulation: <reason>` on this line for a reviewed exception.",
            file=sys.stderr,
        )

    dead = sorted((baseline - now).elements())
    for key in dead:
        print(f"FAIL [dead] {key}")
    if dead:
        print(
            f"\n{len(dead)} line(s) of {BASELINE_PATH.name} match nothing in the tree. "
            f"Drop them: python3 scripts/check_cfg_encapsulation.py --update-baseline"
        )

    grown = ratchet.report_growth(REPO_ROOT, BASELINE_PATH, "\t")

    if grandfathered:
        print(f"({grandfathered} pre-existing violation(s) grandfathered by {BASELINE_PATH.name} -- not fixed, not failing)")

    if new_violations:
        print(f"\nFAIL: {len(new_violations)} new platform cfg encapsulation violation(s)", file=sys.stderr)
    if new_violations or dead or grown:
        return 1

    print(f"OK: no new platform cfg encapsulation violations ({grandfathered} pre-existing, grandfathered)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
