#!/usr/bin/env python3
"""Enforce the minimal public API surface across all `pixelflow*` crates.

The rule (AGENTS.md, docs/DENOTATION.md, and each crate's intent.md):
every PixelFlow crate exposes only its minimal target public surface:

  - pixelflow:           Kernel, Lattice, Manifold, Cpu, Metal, WebGpu
  - pixelflow-core:      Kernel, Lattice, Manifold, Cpu, Metal, WebGpu,
                         harmonics, quadrature
  - pixelflow-compiler:  kernel, kernel_raw
  - pixelflow-svg:       include_svg
  - pixelflow-ml:        graphics
  - pixelflow-graphics:  authoring modules (colors, coord, fonts, lighting,
                         noise, render, scene3d, sdf, space, svg, ui, unit,
                         vector, warp) + Font, Frame, Color, NamedColor,
                         Pixel, PlatformPixel, Rgba8, Bgra8
  - pixelflow-runtime:   core window/event/command API (AppData,
                         AppManagement, ColorSpace, CursorIcon, EngineConfig,
                         EngineEvent*, EngineHandle, EngineTroupe, FrameTarget,
                         PerformanceConfig, RuntimeError,
                         UnregisteredEngineHandle, WindowConfig,
                         WindowDescriptor, WindowId, geometry, input)
  - pixelflow-runtime/src/api/mod.rs:  public (private is a leak)

Every other public export from those crate roots must appear on
`scripts/pixelflow_exports_exceptions.txt`.

That exceptions file ONLY SHRINKS, enforced by three failures:
  - `new`:   a public export not in ALLOWED_EXPORTS and not in exceptions.txt
  - `dead`:  an entry in exceptions.txt that is no longer exported (drop with
             `python3 scripts/check_pixelflow_exports.py --update-exceptions`,
             which only removes dead lines and never adds new ones)
  - `grown`: an entry in exceptions.txt that the merge base did not hold
             (baseline_ratchet.py)

Unexpected wildcard re-exports (`pub use foo::*;`) fail immediately so new
exports cannot be smuggled behind a glob.
"""
import re
import sys
from collections import Counter
from pathlib import Path

import baseline_ratchet as ratchet

ROOT = Path(__file__).resolve().parent.parent
EXCEPTIONS = Path(__file__).resolve().parent / "pixelflow_exports_exceptions.txt"

HEADER = """\
# Public exports across `pixelflow*` crates beyond each crate's minimal target
# surface (see scripts/check_pixelflow_exports.py and each crate's intent.md).
#
# This list ONLY SHRINKS. Do not add anything new to this file.
# Remove an export from its crate root, then drop its line with:
#   python3 scripts/check_pixelflow_exports.py --update-exceptions
# Format: <path>\\t<export_name>
"""

CORE_SURFACE = frozenset({
    "Kernel",
    "Lattice",
    "Manifold",
    "Cpu",
    "Metal",
    "WebGpu",
})

ALLOWED_BY_FILE = {
    "pixelflow/src/lib.rs": CORE_SURFACE,
    "pixelflow-core/src/lib.rs": CORE_SURFACE | frozenset({
        "harmonics",
        "quadrature",
    }),
    "pixelflow-compiler/src/lib.rs": frozenset({
        "kernel",
        "kernel_raw",
    }),
    "pixelflow-svg/src/lib.rs": frozenset({
        "include_svg",
    }),
    "pixelflow-ml/src/lib.rs": frozenset({
        "graphics",
    }),
    "pixelflow-graphics/src/lib.rs": frozenset({
        # Authoring & rendering modules
        "colors",
        "coord",
        "fonts",
        "lighting",
        "noise",
        "render",
        "scene3d",
        "sdf",
        "space",
        "svg",
        "ui",
        "unit",
        "vector",
        "warp",
        # Root convenience re-exports
        "Bgra8",
        "Color",
        "Font",
        "Frame",
        "NamedColor",
        "Pixel",
        "PlatformPixel",
        "Rgba8",
    }),
    "pixelflow-runtime/src/lib.rs": frozenset({
        # Core event / command / lifecycle API
        "AppData",
        "AppManagement",
        "ColorSpace",
        "CursorIcon",
        "EngineConfig",
        "EngineEvent",
        "EngineEventControl",
        "EngineEventData",
        "EngineEventManagement",
        "EngineHandle",
        "EngineTroupe",
        "FrameTarget",
        "PerformanceConfig",
        "RuntimeError",
        "UnregisteredEngineHandle",
        "WindowConfig",
        "WindowDescriptor",
        "WindowId",
        # Geometry & input vocabularies
        "geometry",
        "input",
    }),
    "pixelflow-runtime/src/api/mod.rs": frozenset({
        "public",
    }),
}

# Matches top-level `pub` NOT followed by `(` (so pub(crate), pub(super), pub(in ...) are excluded).
PUB_ITEM = re.compile(
    r"\bpub\b(?!\s*\()\s+"
    r"(?:(?:async|unsafe|const|default)\s+)*"
    r"(?:extern\s+(?:\"[^\"]*\"\s+)?)?"
    r"(mod|use|struct|enum|trait|type|fn|const|static|macro)\b"
)


def strip_comments_and_strings(source: str) -> str:
    """Replace comments and string/char literals with spaces, preserving newlines."""
    out = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        # Line comment
        if ch == "/" and nxt == "/":
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            continue
        # Block comment (nested in Rust)
        if ch == "/" and nxt == "*":
            depth = 1
            out.extend("  ")
            i += 2
            while i < n and depth > 0:
                if source[i] == "/" and i + 1 < n and source[i + 1] == "*":
                    depth += 1
                    out.extend("  ")
                    i += 2
                elif source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    depth -= 1
                    out.extend("  ")
                    i += 2
                else:
                    out.append("\n" if source[i] == "\n" else " ")
                    i += 1
            continue
        # Raw string r#"..."#
        if ch == "r" and (nxt == '"' or nxt == "#"):
            j = i + 1
            hashes = 0
            while j < n and source[j] == "#":
                hashes += 1
                j += 1
            if j < n and source[j] == '"':
                out.extend(" " * (j - i + 1))
                i = j + 1
                end_seq = '"' + "#" * hashes
                while i < n and not source.startswith(end_seq, i):
                    out.append("\n" if source[i] == "\n" else " ")
                    i += 1
                if i < n:
                    out.extend(" " * len(end_seq))
                    i += len(end_seq)
                continue
        # Normal string literal
        if ch == '"':
            out.append(" ")
            i += 1
            while i < n:
                if source[i] == "\\" and i + 1 < n:
                    out.extend("  ")
                    i += 2
                elif source[i] == '"':
                    out.append(" ")
                    i += 1
                    break
                else:
                    out.append("\n" if source[i] == "\n" else " ")
                    i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def skip_balanced(text: str, pos: int, open_ch: str, close_ch: str) -> int:
    """Advance past a balanced delimiter pair starting at `pos`."""
    assert text[pos] == open_ch
    depth = 1
    pos += 1
    n = len(text)
    while pos < n and depth > 0:
        if text[pos] == open_ch:
            depth += 1
        elif text[pos] == close_ch:
            depth -= 1
        pos += 1
    return pos


def strip_attributes(text: str) -> str:
    """Blank out #[...] and #![...] attributes so they don't confuse item scanning."""
    out = list(text)
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "#":
            j = i + 1
            if j < n and text[j] == "!":
                j += 1
            while j < n and text[j].isspace():
                j += 1
            if j < n and text[j] == "[":
                end = skip_balanced(text, j, "[", "]")
                for k in range(i, end):
                    if out[k] != "\n":
                        out[k] = " "
                i = end
                continue
        i += 1
    return "".join(out)


def parse_use_tree(tree: str, prefix: str = "") -> list[str]:
    """Expand a Rust `use` tree into exported names (or `<path>::*` for globs)."""
    tree = tree.strip()
    if not tree:
        return []
    parts = []
    depth = 0
    start = 0
    for idx, ch in enumerate(tree):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(tree[start:idx].strip())
            start = idx + 1
    tail = tree[start:].strip()
    if tail:
        parts.append(tail)

    if len(parts) > 1:
        names = []
        for part in parts:
            names.extend(parse_use_tree(part, prefix))
        return names

    item = parts[0]
    if "{" in item:
        brace = item.index("{")
        sub_prefix = item[:brace].strip().rstrip(":")
        close = item.rindex("}")
        inner = item[brace + 1 : close]
        full_prefix = f"{prefix}::{sub_prefix}" if prefix and sub_prefix else (sub_prefix or prefix)
        return parse_use_tree(inner, full_prefix)

    as_match = re.search(r"\s+as\s+([A-Za-z_][A-Za-z0-9_]*)\s*$", item)
    if as_match:
        alias = as_match.group(1)
        return [] if alias == "_" else [alias]

    if item == "self":
        return [prefix.rsplit("::", 1)[-1]] if prefix else []

    if item == "*" or item.endswith("::*"):
        full = f"{prefix}::{item}" if prefix else item
        return [full]

    return [item.rsplit("::", 1)[-1]]


def extract_top_level_pub_exports(source: str) -> list[str]:
    """Return all top-level `pub` exported names in a Rust module source.

    Globs are returned as `<path>::*` so the caller can expand known internal
    globs or reject unexpected ones.
    """
    cleaned = strip_attributes(strip_comments_and_strings(source))
    exports = []
    i = 0
    n = len(cleaned)
    depth = 0
    while i < n:
        ch = cleaned[i]
        if ch == "{":
            depth += 1
            i += 1
            continue
        if ch == "}":
            depth = max(0, depth - 1)
            i += 1
            continue
        if depth != 0:
            i += 1
            continue
        if ch == "p" and (i == 0 or not (cleaned[i - 1].isalnum() or cleaned[i - 1] == "_")):
            m = PUB_ITEM.match(cleaned, i)
            if m:
                kind = m.group(1)
                pos = m.end()
                if kind == "use":
                    semi = cleaned.find(";", pos)
                    if semi == -1:
                        break
                    exports.extend(parse_use_tree(cleaned[pos:semi]))
                    i = semi + 1
                    continue
                ident_m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)", cleaned[pos:])
                if ident_m:
                    exports.append(ident_m.group(1))
                    i = pos + ident_m.end()
                    continue
        i += 1
    return exports


def extract_inline_mod_body(source: str, mod_name: str) -> str:
    """Return the source inside `pub mod <mod_name> { ... }` (or `mod <mod_name> { ... }`)."""
    cleaned = strip_attributes(strip_comments_and_strings(source))
    m = re.search(rf"\bmod\s+{re.escape(mod_name)}\s*\{{", cleaned)
    if not m:
        raise RuntimeError(f"could not find inline `mod {mod_name} {{ ... }}`")
    open_brace = m.end() - 1
    close_brace = skip_balanced(cleaned, open_brace, "{", "}") - 1
    return cleaned[open_brace + 1 : close_brace]


def expand_lattice_exports(
    lattice_mod_source: str,
    native_exports_source: str,
) -> tuple[list[str], list[str]]:
    """Expand `lattice::exports::*` into concrete exported names."""
    exports = []
    globs = []
    mod_body = extract_inline_mod_body(lattice_mod_source, "exports")
    for sub in extract_top_level_pub_exports(mod_body):
        if sub == "super::native_exports::*":
            for nat in extract_top_level_pub_exports(native_exports_source):
                if nat.endswith("::*") or nat == "*":
                    globs.append(nat)
                else:
                    exports.append(nat)
        elif sub.endswith("::*") or sub == "*":
            globs.append(sub)
        else:
            exports.append(sub)
    return exports, globs


def collect_file_exports(
    rel_path: str,
    source: str,
    glob_resolvers: dict[str, callable],
) -> tuple[list[str], list[str]]:
    """Collect public exports for one file, expanding only registered globs."""
    exports = []
    unexpected_globs = []
    for item in extract_top_level_pub_exports(source):
        if item in glob_resolvers:
            sub_exports, sub_globs = glob_resolvers[item]()
            exports.extend(sub_exports)
            unexpected_globs.extend(sub_globs)
        elif item.endswith("::*") or item == "*":
            unexpected_globs.append(item)
        else:
            exports.append(item)
    return sorted(set(exports)), unexpected_globs


def collect_all_exports(root: Path) -> tuple[dict[str, list[str]], list[tuple[str, str]]]:
    """Collect public exports across every checked PixelFlow crate root."""
    lattice_mod = (root / "pixelflow/src/lattice/mod.rs").read_text(encoding="utf-8")
    native_exports = (root / "pixelflow/src/lattice/native_exports.rs").read_text(encoding="utf-8")
    graphics_components = (root / "pixelflow-graphics/src/components/mod.rs").read_text(
        encoding="utf-8"
    )
    runtime_api_public = (root / "pixelflow-runtime/src/api/public.rs").read_text(encoding="utf-8")

    def resolve_lattice():
        return expand_lattice_exports(lattice_mod, native_exports)

    def resolve_plain(src: str):
        items = extract_top_level_pub_exports(src)
        return (
            [x for x in items if not (x.endswith("::*") or x == "*")],
            [x for x in items if x.endswith("::*") or x == "*"],
        )

    resolvers_by_file = {
        "pixelflow/src/lib.rs": {
            "lattice::exports::*": resolve_lattice,
        },
        "pixelflow-core/src/lib.rs": {
            "pixelflow::lattice::exports::*": resolve_lattice,
        },
        "pixelflow-graphics/src/lib.rs": {
            "components::*": lambda: resolve_plain(graphics_components),
        },
        "pixelflow-runtime/src/lib.rs": {
            "api::public::*": lambda: resolve_plain(runtime_api_public),
        },
    }

    by_file = {}
    all_globs = []
    for rel_path in sorted(ALLOWED_BY_FILE):
        source = (root / rel_path).read_text(encoding="utf-8")
        exports, globs = collect_file_exports(
            rel_path, source, resolvers_by_file.get(rel_path, {})
        )
        by_file[rel_path] = exports
        for glob in globs:
            all_globs.append((rel_path, glob))
    return by_file, all_globs


def main(argv: list[str]) -> int:
    by_file, unexpected_globs = collect_all_exports(ROOT)

    if unexpected_globs:
        for rel_path, glob in unexpected_globs:
            print(f"FAIL [glob] {rel_path}: unexpected wildcard re-export `{glob}`")
        print(
            "\nWildcard re-exports are not allowed at PixelFlow crate roots: "
            "explicitly list each public export so the API surface stays auditable."
        )
        return 1

    extra = []
    core_count = 0
    for rel_path, exports in sorted(by_file.items()):
        allowed_set = ALLOWED_BY_FILE[rel_path]
        for name in exports:
            if name in allowed_set:
                core_count += 1
            else:
                extra.append(f"{rel_path}\t{name}")

    now = Counter(extra)
    allowed = (
        ratchet.entries(EXCEPTIONS.read_text(encoding="utf-8"))
        if EXCEPTIONS.exists()
        else Counter()
    )

    if "--update-exceptions" in argv:
        kept = sorted((now & allowed).elements())
        EXCEPTIONS.write_text(HEADER + "".join(f"{key}\n" for key in kept), encoding="utf-8")
        print(f"exceptions: {sum(allowed.values())} -> {len(kept)}")
        allowed = Counter(kept)

    new = now - allowed
    dead = allowed - now

    for key in sorted(new):
        rel_path, name = key.split("\t", 1)
        print(f"FAIL [new] {rel_path}: unexpected public export `{name}`")
    for key in sorted(dead.elements()):
        print(f"FAIL [dead] {key}")

    if new:
        print(
            f"\nFound {len(new)} public export(s) outside the minimal PixelFlow API surface. "
            f"Keep internals `pub(crate)` instead of adding lines to {EXCEPTIONS.name} — "
            "that file only shrinks."
        )
    if dead:
        print(
            f"\n{sum(dead.values())} line(s) of {EXCEPTIONS.name} are no longer exported. "
            "Drop them: python3 scripts/check_pixelflow_exports.py --update-exceptions"
        )

    grown = ratchet.report_growth(ROOT, EXCEPTIONS, "\t")
    if new or dead or grown:
        return 1

    print(
        f"OK: {len(ALLOWED_BY_FILE)} PixelFlow surfaces checked "
        f"({core_count} allowed exports + {sum(allowed.values())} exception(s) "
        f"remaining in {EXCEPTIONS.name})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
