#!/usr/bin/env python3
"""Enforce the emit boundary of the compiler's code generator.

docs/archive/plans/2026-09-12-emit-should-just-emit.md: the emitter -- `emit/`, the
register allocator included -- is handed a finished program and turns it into
bytes. It names nothing upstream of it: no optimizer, no lowering, no scoping,
no driver. And `program/`, the vocabulary and the stages that build it, names
nothing downstream: no allocator, no register, no byte.

The code generator used to be a crate (`pixelflow-codegen`), and the crate
graph backed these rules: an emitter could not name a crate it did not depend
on. Since #1760 it is the module `pixelflow/src/codegen` of the one `pixelflow`
crate, where every sibling module is a `crate::` path away, so this scan is
the only thing left holding the boundary. Its patterns are spelled for that
crate: `crate::search`, `crate::ir::passes`, `crate::codegen::pipeline`. The
spellings of the deleted crates (`pixelflow_search`, `pixelflow_ir::passes`)
cannot compile there and are not looked for.

The rules, over the non-test, non-comment, non-string text of each file:

  Rule E (every `pixelflow/src/codegen/emit/**/*.rs`) may not name
    - `crate::search` (the optimizer),
    - `crate::ir::passes`, `::variance` or `::store` (the passes, and the
      analysis lowering and scoping are made of),
    - a submodule of `program/` (`program::lower`, `program::scopes`,
      `program::guards`, ...): the emitter reads the vocabulary
      `program/mod.rs` defines (`IfGuard`, `ScopedSchedule`, `Def`, ...) and
      nothing behind it. The list is the filesystem's, not a hand-kept one, so
      a submodule added later is covered the day it is added,
    - `codegen::pipeline`, `codegen::jit_cache` (the driver and what drives
      it), by any route: `crate::codegen::pipeline`, `super::pipeline`, or a
      grouped `use crate::codegen::{pipeline::..}`. `crate::pipeline`, the
      measurement harness, is a consumer further upstream still and is caught
      by the same patterns.
      The one exemption is a plain `pub use` re-export
      (`pub use crate::codegen::pipeline::compile;`): it keeps a
      public path where it was and is not a use. `pub(crate) use` and `use`
      are not re-exports and are not exempt, and nothing else is exempt from
      anything else.

  Rule A (`pixelflow/src/codegen/emit/asm.rs`, the assembler, which is also
  scanned by rule E) may not name anything of the crate or its siblings: no
  `crate::` or `super::` path and no `pixelflow_` crate. The assembler is a
  function from a program to a binary, handed the encoder as a value, and
  everything else depends on it, never the reverse.

  Rule P (every `pixelflow/src/codegen/program/**/*.rs`) may not name
    `codegen::emit`, `codegen::isa`, `codegen::pipeline`, `codegen::jit_cache`
    (as `crate::codegen::..`, `super::..` or grouped), `regalloc`,
    `executable` or `CompiledKernel`.
    `program/` MAY name `crate::search`: pricing an arm is its business.

  Rule L (every `pixelflow/src/**/*.rs` outside `codegen/` and outside the
  test-only `tests/` directory) may not name a lane: `PLATFORM_LANES`,
  `platform_lanes`, `jit_vector_bytes`, or the private `codegen::isa` module.
  AGENTS.md: "Nothing outside the emitters names a lane or observes vector
  width." When the code generator was a crate, privacy kept the lattice, the
  IR, the search and the front end from reading the lane count; in one crate
  `pub(crate)` reaches all of them, so the rule is written here.

What is not scanned, deliberately: comments and string literals (prose and
panic messages name the stages freely), and any item gated by `#[cfg(test)]`
or `#[cfg(all(test, ..))]` (a test is a consumer, and reaches wherever it
likes). `#[cfg(not(test))]` and `#[cfg(any(test, ..))]` are NOT exempt: the
first is production code, the second is production code too.

Known loopholes, which a text scan cannot see: crate-root re-exports such as
`crate::ir::LatticeShape`; `use ... as alias` renames, `use` globs and a
module imported then named by its short path (`use crate::codegen as c;
c::pipeline::compile()`, or `use crate::ir; ir::passes::x()`); macro-generated
paths; and a method call into the driver from non-test emit code. A file that
is test-only by its parent's `mod` declaration is scanned as production (the
one exception is `pixelflow/src/tests/`, which rule L skips by name), and so
is a file whose own `#![cfg(test)]` is an inner attribute (only `#[cfg(test)]`
is recognised) -- a false positive there is loud, never silent. An
unrecognised shape is always scanned, never skipped: the failure direction is
more text, not less.

There is no baseline file. Zero hits is the bar, and an exemption is a
reviewed edit to this script.

Usage:
  check_emit_boundary.py             scan the tree
  check_emit_boundary.py --self-test run the scanner over in-memory cases and
                                     synthetic trees, and fail if any pattern
                                     of any rule was never seen to fire
"""
import contextlib
import io
import re
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CRATE_SRC = REPO_ROOT / "pixelflow" / "src"
SRC = CRATE_SRC / "codegen"
# Rule L does not scan these, relative to the crate's `src/`: the code
# generator itself, and the directory `lib.rs` declares `#[cfg(test)] mod tests`.
LANE_OWNER = Path("codegen")
TEST_ONLY = Path("tests")
ASSEMBLER = Path("emit") / "asm.rs"

ITEM_KEYWORDS = (
    "fn", "mod", "impl", "struct", "enum", "trait", "type", "use", "const",
    "static", "extern", "union", "macro_rules",
)
BLOCK_KEYWORDS = ("if", "match", "for", "loop", "while")
CFG_TEST = re.compile(
    r"#\s*\[\s*cfg\s*\(\s*(test|all\s*\(\s*(?:[^()]*,\s*)?test\b[^)]*\))\s*\)\s*\]"
)
# A re-export is `pub use` exactly: `pub(crate) use` is a use with a narrower
# audience, not a public path kept in place.
PUB_USE = re.compile(r"\bpub\s+use\b[^;]*;")


def blank(text, a, b):
    """`text[a:b]` as spaces, newlines kept so line numbers stay true."""
    return text[:a] + "".join("\n" if c == "\n" else " " for c in text[a:b]) + text[b:]


def strip_comments_and_strings(src):
    """Comments, string literals (plain, raw, byte) and char literals, blanked."""
    out = list(src)
    i, n = 0, len(src)

    def blank_range(a, b):
        for k in range(a, b):
            if out[k] != "\n":
                out[k] = " "

    while i < n:
        c = src[i]
        if src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            blank_range(i, j)
            i = j
        elif src.startswith("/*", i):
            depth, j = 1, i + 2
            while j < n and depth:
                if src.startswith("/*", j):
                    depth += 1
                    j += 2
                elif src.startswith("*/", j):
                    depth -= 1
                    j += 2
                else:
                    j += 1
            blank_range(i, j)
            i = j
        elif (
            c in "rb"
            and re.match(r'(?:br|b|r)#*"', src[i:i + 12])
            and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_"))
        ):
            m = re.match(r'(b?)(r?)(#*)"', src[i:])
            prefix_len = len(m.group(1)) + len(m.group(2)) + len(m.group(3)) + 1
            raw = m.group(2) == "r"
            hashes = m.group(3)
            j = i + prefix_len
            if raw:
                end = src.find('"' + hashes, j)
                end = n if end < 0 else end + 1 + len(hashes)
            else:
                end = j
                while end < n and src[end] != '"':
                    end += 2 if src[end] == "\\" else 1
                end += 1
            blank_range(i, end)
            i = end
        elif c == '"':
            j = i + 1
            while j < n and src[j] != '"':
                j += 2 if src[j] == "\\" else 1
            blank_range(i, j + 1)
            i = j + 1
        elif c == "'":
            if i + 1 < n and src[i + 1] == "\\":
                j = src.find("'", i + 3)
                blank_range(i, j + 1)
                i = j + 1
            elif i + 2 < n and src[i + 2] == "'":
                blank_range(i, i + 3)
                i += 3
            else:
                i += 1  # a lifetime, not a char literal
        else:
            i += 1
    return "".join(out)


def skip_ws(t, i):
    while i < len(t) and t[i].isspace():
        i += 1
    return i


def skip_attrs(t, i):
    """Index of the first token after any `#[..]` attributes at `i`."""
    while True:
        i = skip_ws(t, i)
        if t.startswith("#", i) and t[skip_ws(t, i + 1):].startswith("["):
            j = skip_ws(t, i + 1)
            depth = 0
            while j < len(t):
                if t[j] == "[":
                    depth += 1
                elif t[j] == "]":
                    depth -= 1
                    if depth == 0:
                        j += 1
                        break
                j += 1
            i = j
        else:
            return i


def item_extent(t, i):
    """End of the item or fragment that starts at `i`.

    An item ends at its first top-level `;`, or at the `}` matching its first
    top-level `{`, whichever comes first. A fragment (a field, a struct-literal
    field, a statement, an expression) ends at its first depth-0 `,` or `;`, or
    at the matching `}` if it begins with one. EVERY extent also ends at an
    unmatched closer, not consuming it: without that a `#[cfg(test)]` last
    field with no trailing comma never meets a terminator and the blanking runs
    past the enclosing `}` into production code, which hides violations.
    """
    m = re.match(r"(?:pub\s*(?:\([^)]*\))?\s*)?(?:(?:unsafe|async|const)\s+)*", t[i:])
    k = i + (m.end() if m else 0)
    w = re.match(r"[A-Za-z_]+", t[k:])
    word = w.group(0) if w else ""
    is_item = word in ITEM_KEYWORDS
    depth = 0
    p = i
    n = len(t)
    if is_item:
        while p < n:
            c = t[p]
            if c in "([":
                depth += 1
            elif c in ")]":
                depth -= 1
                if depth < 0:
                    return p
            elif c == "{" and depth == 0:
                d = 1
                p += 1
                while p < n and d:
                    d += (t[p] == "{") - (t[p] == "}")
                    p += 1
                return p
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth < 0:
                    return p
            elif c == ";" and depth == 0:
                return p + 1
            p += 1
        return n
    if t.startswith("{", i):
        d = 0
        while p < n:
            d += (t[p] == "{") - (t[p] == "}")
            p += 1
            if d == 0:
                return p
        return n
    if word in BLOCK_KEYWORDS or (word == "" and t.startswith("{", k)):
        # A block-like statement (`if`, `match`, `for`, `loop`, `while`,
        # `unsafe { .. }`) ends at the `}` of its first block, not at the next
        # `,` or `;`, which belongs to the statement after it. An `else` chain
        # past that `}` stays scanned: more text, never less.
        while p < n:
            c = t[p]
            if c in "([":
                depth += 1
            elif c in ")]":
                depth -= 1
                if depth < 0:
                    return p
            elif c == "{" and depth == 0:
                d = 1
                p += 1
                while p < n and d:
                    d += (t[p] == "{") - (t[p] == "}")
                    p += 1
                return p
            elif c in ",;" and depth == 0:
                return p + 1
            p += 1
        return n
    while p < n:
        c = t[p]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth < 0:
                return p
        elif c in ",;" and depth == 0:
            return p + 1
        p += 1
    return n


def blank_cfg_test(t):
    """Every item gated by `#[cfg(test)]` or `#[cfg(all(test, ..))]`, blanked."""
    pos = 0
    while True:
        m = CFG_TEST.search(t, pos)
        if not m:
            return t
        a = m.start()
        i = skip_attrs(t, m.end())
        end = item_extent(t, i)
        t = blank(t, a, end)
        pos = end


def cleaned(src):
    return blank_cfg_test(strip_comments_and_strings(src))


def blank_reexports(t):
    """Every plain `pub use ..;` statement, blanked."""
    return PUB_USE.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), t)


def lineno(t, pos):
    return t.count("\n", 0, pos) + 1


def rules(program_submodules):
    """`{scope: [(pattern, exempt_reexports)]}`."""
    sub = "|".join(sorted(program_submodules))
    crate = r"\b(?:crate|super)\s*::\s*"
    emit = [
        (crate + r"search\b", False),
        (crate + r"\{[^;]*?\bsearch\b", False),
        (r"\bir\s*::\s*(?:passes|variance|store)\b", False),
        (r"\bir\s*::\s*\{[^;]*?\b(?:passes|variance|store)\b", False),
        (rf"\bprogram\s*::\s*(?:{sub})\b", False),
        (rf"\bprogram\s*::\s*\{{[^;]*?\b(?:{sub})\b", False),
        (r"\bprogram\s*::\s*\*", False),
        (crate + r"jit_cache\b", False),
        (crate + r"\{[^;]*?\bjit_cache\b", False),
        (r"\bcodegen\s*::\s*jit_cache\b", False),
        (r"\bcodegen\s*::\s*\{[^;]*?\bjit_cache\b", False),
        (crate + r"pipeline\b", True),
        (crate + r"\{[^;]*?\bpipeline\b", True),
        (r"\bcodegen\s*::\s*pipeline\b", True),
        (r"\bcodegen\s*::\s*\{[^;]*?\bpipeline\b", True),
    ]
    downstream = r"(?:emit|isa|pipeline|jit_cache)"
    program = [
        (crate + downstream + r"\b", False),
        (crate + r"\{[^;]*?\b" + downstream + r"\b", False),
        (r"\bcodegen\s*::\s*" + downstream + r"\b", False),
        (r"\bcodegen\s*::\s*\{[^;]*?\b" + downstream + r"\b", False),
        (r"\bregalloc\b", False),
        (r"\bexecutable\b", False),
        (r"\bCompiledKernel\b", False),
    ]
    assembler = [
        (r"\b(?:crate|super)\s*::", False),
        (r"\bpixelflow_\w+", False),
    ]
    lane = [
        (r"\bPLATFORM_LANES\b", False),
        (r"\bplatform_lanes\b", False),
        (r"\bjit_vector_bytes\b", False),
        (r"\bcodegen\s*::\s*isa\b", False),
        (r"\bcodegen\s*::\s*\{[^;]*?\bisa\b", False),
    ]
    return {"E": emit, "P": program, "A": assembler, "L": lane}


def scan(src, scope, program_submodules, fired=None):
    """`[(line, token)]` for every boundary violation in `src`.

    `fired`, when given, collects `(scope, pattern)` for each pattern that
    matched: the self-test uses it to prove no pattern is dead.
    """
    text = cleaned(src)
    without_reexports = blank_reexports(text)
    hits = set()
    for pattern, exempt_reexports in rules(program_submodules)[scope]:
        haystack = without_reexports if exempt_reexports else text
        for m in re.finditer(pattern, haystack, re.S):
            hits.add((lineno(haystack, m.start()), re.sub(r"\s+", " ", m.group(0))[:70]))
            if fired is not None:
                fired.add((scope, pattern))
    return sorted(hits)


def program_submodules(program_dir):
    """The submodules of `program/`, read off the filesystem."""
    mods = {p.stem for p in program_dir.glob("*.rs") if p.stem != "mod"}
    return mods | {p.name for p in program_dir.iterdir() if p.is_dir()}


def lane_scope(crate_src):
    """Every `.rs` file rule L scans: the crate, less codegen and the tests."""
    return sorted(
        path
        for path in crate_src.rglob("*.rs")
        if LANE_OWNER not in path.relative_to(crate_src).parents
        and TEST_ONLY not in path.relative_to(crate_src).parents
    )


def check_tree(crate_src=CRATE_SRC):
    src = crate_src / LANE_OWNER
    if not (src / "program").is_dir():
        # A moved code generator would otherwise scan nothing and say OK.
        print(f"FAIL: {src} holds no program/ directory", file=sys.stderr)
        return 1
    subs = program_submodules(src / "program")
    failures, files, assembler = 0, 0, False
    scopes_of = {}
    for scope, directory in (("E", src / "emit"), ("P", src / "program")):
        found = sorted(directory.rglob("*.rs"))
        if not found:
            # A renamed or emptied scope would otherwise scan nothing and say OK.
            print(f"FAIL: {directory.relative_to(crate_src)}/ holds no .rs files", file=sys.stderr)
            return 1
        for path in found:
            # The assembler answers to rule A as well as to its directory's.
            is_assembler = path == src / ASSEMBLER
            assembler |= is_assembler
            scopes_of[path] = [scope] + (["A"] if is_assembler else [])
    outside = lane_scope(crate_src)
    if not outside:
        # The crate is more than its code generator; an empty set is a moved crate.
        print(f"FAIL: {crate_src} holds no .rs files outside {LANE_OWNER}/", file=sys.stderr)
        return 1
    for path in outside:
        scopes_of[path] = ["L"]
    for path, scopes in sorted(scopes_of.items()):
        files += 1
        for scope_name in scopes:
            for line, token in scan(path.read_text(), scope_name, subs):
                failures += 1
                print(
                    f"FAIL: {path.relative_to(crate_src)}:{line}: names {token} [rule {scope_name}]",
                    file=sys.stderr,
                )
    if not assembler:
        # A renamed or moved assembler would otherwise escape rule A and say OK.
        print(f"FAIL: the assembler {ASSEMBLER} was not found", file=sys.stderr)
        return 1
    if failures:
        print(f"{failures} emit-boundary violation(s)", file=sys.stderr)
        return 1
    print(f"OK: emit/ and program/ boundaries hold, and no lane is named outside codegen/ ({files} files)")
    return 0


def self_test():
    subs = {"lower", "scopes", "guards", "layout", "ownership", "tree"}
    cases = []
    fired = set()

    def case(name, src, want, scope="E"):
        cases.append((name, len(scan(src, scope, subs, fired)), want))

    token = "use crate::search::egraph::CostModel;"
    case("a plain use", token + "\n", 1)
    case("line comment", "// " + token + "\n", 0)
    case("doc comment", "/// " + token + "\n", 0)
    case("block comment", "/* " + token + " */\n", 0)
    case("string", 'const S: &str = "crate::search::x";\n', 0)
    case("raw string", 'const S: &str = r#"crate::search::x"#;\n', 0)
    case(
        "cfg(test) fn with where commas",
        "#[cfg(test)]\nfn f<T>() where A: X, B: Y {\n  use crate::search::x;\n}\n",
        0,
    )
    case("cfg(test) mod", "#[cfg(test)]\nmod tests {\n  use crate::search::x;\n}\n", 0)
    case("cfg(test) use", "#[cfg(test)]\nuse crate::search::x;\n", 0)
    case(
        "cfg(test) field",
        "struct S {\n  #[cfg(test)]\n  field: crate::search::T,\n  other: u8,\n}\n",
        0,
    )
    case(
        "cfg(test) struct-literal field",
        "fn f() -> S { S {\n  #[cfg(test)]\n  reads: crate::search::Z,\n  b: 1 } }\n",
        0,
    )
    case(
        "cfg(test) statement",
        "fn f() {\n  #[cfg(test)]\n  self.h.set(crate::search::Z);\n}\n",
        0,
    )
    case(
        "cfg(all(test, unix)) mod",
        "#[cfg(all(test, unix))]\nmod m {\n use crate::search::x;\n}\n",
        0,
    )
    case(
        "cfg(not(test)) is production",
        "#[cfg(not(test))]\nfn f() { let _ = crate::search::x; }\n",
        1,
    )
    case(
        "cfg(any(test, unix)) is production",
        "#[cfg(any(test, unix))]\nfn f() { let _ = crate::search::x; }\n",
        1,
    )
    case(
        "violation right after a cfg(test) item with commas in its where-clause",
        "#[cfg(test)]\nfn f<T>() where A: X, B: Y {}\nuse crate::search::x;\n",
        1,
    )
    case(
        "cfg(test) last field with no trailing comma, then a violation",
        "struct S {\n  #[cfg(test)]\n  field: u8\n}\nuse crate::search::x;\n",
        1,
    )
    case(
        "cfg(test) last struct-literal field with no comma, then a violation",
        "fn f() -> S { S { b: 1,\n  #[cfg(test)]\n  reads: 0 } }\nuse crate::search::x;\n",
        1,
    )
    case(
        "multi-line grouped crate::ir use",
        "use crate::ir::{\n kind::OpKind,\n passes::lattice::Collapse,\n};\n",
        1,
    )
    case("crate::ir::kind is fine", "use crate::ir::kind::OpKind;\n", 0)
    case("program vocabulary is fine", "use crate::program::{Def, ScheduledOp};\n", 0)
    case("grouped program submodule", "use crate::program::{Def, scopes::lay_out};\n", 1)
    case("program::tree", "use crate::program::tree::Tree;\n", 1)
    case("program::lower", "use crate::program::lower::arena_to_schedule;\n", 1)
    case("program glob", "use crate::program::*;\n", 1)
    case("pub use of a program submodule is still flagged", "pub use crate::program::tree::Tree;\n", 1)
    case("use of the driver", "use crate::pipeline::compile;\n", 1)
    case("a path into the driver", "fn f() { crate::pipeline::origin(); }\n", 1)
    case("pub use re-export of the driver is exempt", "pub use crate::pipeline::{compile, origin};\n", 0)
    case(
        "multi-line pub use re-export of the driver is exempt",
        "pub use crate::pipeline::{\n    compile,\n    origin,\n};\n",
        0,
    )
    case("pub(crate) use of the driver is not a re-export", "pub(crate) use crate::pipeline::compile;\n", 1)
    case("the exemption ends at the statement", "pub use crate::pipeline::compile;\nuse crate::pipeline::origin;\n", 1)
    case("pub use of the cache is still flagged", "pub use crate::jit_cache::compile;\n", 1)
    case("pub use of the search is still flagged", "pub use crate::search::egraph::CostModel;\n", 1)
    case("grouped crate:: use of the driver", "use crate::{error, pipeline::compile};\n", 1)
    case("grouped crate:: use of the cache", "use crate::{jit_cache::compile};\n", 1)
    case("multi-line grouped crate:: use", "use crate::{\n    error,\n    jit_cache::K,\n};\n", 1)
    case("grouped super::super:: use of the driver", "use super::super::{pipeline};\n", 1)
    case("grouped crate:: use of other things is fine", "use crate::{error::CompileError, program::Def};\n", 0)
    case("a name that only starts with pipeline", "use crate::{pipeline_stats::X};\n", 0)
    case("pub use of a grouped driver path is exempt", "pub use crate::{pipeline::{compile, origin}};\n", 0)
    case("P: grouped crate:: use of the emitter", "use crate::{emit::x};\n", 1, "P")
    case("P: grouped crate:: use of the isa", "use crate::{error, isa::Isa};\n", 1, "P")
    case("P: grouped crate:: use of other things is fine", "use crate::{error::CompileError};\n", 0, "P")
    case(
        "cfg(test) if statement, then a violation",
        "fn f() {\n  #[cfg(test)]\n  if c { x(); }\n  crate::pipeline::compile();\n}\n",
        1,
    )
    case(
        "cfg(test) match statement, then a violation",
        "fn f() {\n  #[cfg(test)]\n  match c { _ => {} }\n  crate::pipeline::compile();\n}\n",
        1,
    )
    case(
        "cfg(test) unsafe block, then a violation",
        "fn f() {\n  #[cfg(test)]\n  unsafe { g(); }\n  crate::pipeline::compile();\n}\n",
        1,
    )
    case(
        "cfg(test) if statement hides what is inside it",
        "fn f() {\n  #[cfg(test)]\n  if c { crate::pipeline::compile(); }\n}\n",
        0,
    )
    case("P: emit", "use crate::emit::guards::X;\n", 1, "P")
    case("P: regalloc", "fn f(d: regalloc::Def) {}\n", 1, "P")
    case("P: executable and CompiledKernel", "use executable::CompiledKernel;\n", 2, "P")
    case("P: pipeline", "use crate::pipeline::compile;\n", 1, "P")
    case("P: pub use does not exempt the pipeline", "pub use crate::pipeline::compile;\n", 1, "P")
    case("P may name the search", token + "\n", 0, "P")
    case("A: crate path", "use crate::emit::Label;\n", 1, "A")
    case("A: super path", "use super::Gpr;\n", 1, "A")
    case("A: grouped crate path", "use crate::{emit::Label, error};\n", 1, "A")
    case("A: a sibling crate", "use pixelflow_core::Kernel;\n", 1, "A")
    case("A: alloc is not the crate", "use alloc::vec::Vec;\n", 0, "A")
    case("A: self is its own", "use self::inner::X;\n", 0, "A")
    case("A: prose and tests may name the crate", "// use crate::x;\n#[cfg(test)]\nmod t { use super::*; }\n", 0, "A")
    case("P: a cfg(test) item may name the driver", "#[cfg(test)]\nmod tests {\n use crate::pipeline::schedule_for;\n}\n", 0, "P")
    case(
        "a lifetime is not a char literal",
        "fn f<'a>(x: &'a str) -> &'a str { x }\nuse crate::search::x;\n",
        1,
    )
    case("a quote char literal", "const Q: char = '\"';\nuse crate::search::x;\n", 1)

    # The spellings the merged crate uses. Before these, every pattern above
    # was written for crates that no longer exist and the scan could not fail.
    case("the optimizer by a super path", "fn f() { super::super::search::runtime::x(); }\n", 1)
    case("grouped crate:: use of the optimizer", "use crate::{ir::kind::OpKind, search::runtime};\n", 1)
    case("the old optimizer crate is not a path in this crate", "use search_model::X;\n", 0)
    case("the variance analysis", "use crate::ir::variance::Variance;\n", 1)
    case("the kernel store", "use crate::ir::store::KernelStore;\n", 1)
    case("crate::ir::kind is fine", "use crate::ir::kind::OpKind;\n", 0)
    case("the driver by its full path", "use crate::codegen::pipeline::compile;\n", 1)
    case("a call into the driver by its full path", "fn f() { crate::codegen::pipeline::origin(); }\n", 1)
    case("grouped codegen:: use of the driver", "use crate::codegen::{error, pipeline::compile};\n", 1)
    case(
        "pub use re-export of the driver by its full path is exempt",
        "pub use crate::codegen::pipeline::compile_rows_with_schedule;\n",
        0,
    )
    case("pub(crate) use of the full-path driver is not a re-export", "pub(crate) use crate::codegen::pipeline::compile;\n", 1)
    case("the cache by its full path", "use crate::codegen::jit_cache::compile;\n", 1)
    case("the cache by a super path", "use super::jit_cache::K;\n", 1)
    case("grouped codegen:: use of the cache", "use crate::codegen::{\n    error,\n    jit_cache::K,\n};\n", 1)
    case("pub use of the full-path cache is still flagged", "pub use crate::codegen::jit_cache::compile;\n", 1)
    case("the measurement harness is upstream too", "use crate::pipeline::jit_bench::BenchSession;\n", 1)
    case("P: the emitter by its full path", "use crate::codegen::emit::Label;\n", 1, "P")
    case("P: the emitter by a super path", "use super::emit::Label;\n", 1, "P")
    case("P: the isa by its full path", "use crate::codegen::isa::Isa;\n", 1, "P")
    case("P: grouped codegen:: use of the isa", "use crate::codegen::{error, isa::Isa};\n", 1, "P")
    case("P: the driver by its full path", "use crate::codegen::pipeline::compile;\n", 1, "P")
    case("P: the cache by its full path", "use crate::codegen::jit_cache::K;\n", 1, "P")
    case("P: the codegen error type is fine", "use crate::codegen::error::CompileError;\n", 0, "P")
    case("L: the lane count", "fn f() -> u32 { crate::codegen::PLATFORM_LANES.get() }\n", 1, "L")
    case("L: the lane count's source", "fn f() { host_policy::platform_lanes(); }\n", 1, "L")
    case("L: the vector width", "fn lanes() -> usize { jit_vector_bytes() / 4 }\n", 1, "L")
    case("L: the isa module", "use crate::codegen::isa::Target;\n", 1, "L")
    case("L: grouped codegen:: use of the isa", "use crate::codegen::{error, isa::Target};\n", 1, "L")
    case("L: prose may name a lane", "/// Reads `PLATFORM_LANES` nowhere.\nfn f() {}\n", 0, "L")
    case("L: a test may name a lane", "#[cfg(test)]\nmod t { use crate::codegen::PLATFORM_LANES; }\n", 0, "L")
    case("L: the rest of codegen is not a lane", "use crate::codegen::jit_cache::compile;\n", 0, "L")
    case("L: a name that only contains a lane's", "fn lanes() -> usize { my_platform_lanes_hint }\n", 0, "L")

    # Every pattern of every rule must have fired above. A pattern nothing can
    # trip is how this check went green while checking nothing: its patterns
    # named crates that had been merged away, and its fixtures named them too.
    for scope, patterns in sorted(rules(subs).items()):
        for pattern, _ in patterns:
            cases.append((f"rule {scope} pattern fires on some fixture: {pattern}", (scope, pattern) in fired, True))

    # Synthetic trees. Each failing tree differs from the passing one in a
    # single file, so its failure is that file's.
    clean = {
        "codegen/emit/other.rs": "",
        "codegen/emit/asm.rs": "",
        "codegen/program/mod.rs": "",
        "codegen/mod.rs": "pub(crate) static PLATFORM_LANES: u32 = 8;\n",
        "tests/lanes.rs": "use crate::codegen::PLATFORM_LANES;\n",
        "lattice/mod.rs": "fn f() {}\n",
    }

    def without(name):
        return {k: v for k, v in clean.items() if k != name}

    for name, files, want in (
        ("a clean tree passes", clean, 0),
        ("a tree without the assembler fails", without("codegen/emit/asm.rs"), 1),
        ("a tree with no code generator fails", {"lattice/mod.rs": ""}, 1),
        ("a tree with nothing but codegen and tests fails", without("lattice/mod.rs"), 1),
        (
            "the optimizer named in emit/ fails the tree",
            clean | {"codegen/emit/other.rs": "use crate::search::runtime::RowSearch;\n"},
            1,
        ),
        (
            "the emitter named in program/ fails the tree",
            clean | {"codegen/program/mod.rs": "use crate::codegen::emit::Label;\n"},
            1,
        ),
        (
            "the crate named in the assembler fails the tree",
            clean | {"codegen/emit/asm.rs": "use crate::codegen::error::CompileError;\n"},
            1,
        ),
        (
            "a lane named in the lattice fails the tree",
            clean | {"lattice/mod.rs": "fn f() -> u32 { crate::codegen::PLATFORM_LANES }\n"},
            1,
        ),
    ):
        with tempfile.TemporaryDirectory() as root:
            crate_src = Path(root)
            for file, text in files.items():
                (crate_src / file).parent.mkdir(parents=True, exist_ok=True)
                (crate_src / file).write_text(text)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                got = check_tree(crate_src)
        cases.append((name, got, want))

    failed = [c for c in cases if c[1] != c[2]]
    for name, got, want in failed:
        print(f"self-test FAIL: {name}: got {got}, want {want}", file=sys.stderr)
    if failed:
        return 1
    print(f"self-test OK: {len(cases)} cases")
    return 0


def main():
    if sys.argv[1:] == ["--self-test"]:
        return self_test()
    if sys.argv[1:]:
        print(__doc__, file=sys.stderr)
        return 2
    return check_tree()


if __name__ == "__main__":
    sys.exit(main())
