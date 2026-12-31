#!/usr/bin/env python3
"""Hold platform selection to the three seams.

The rule (AGENTS.md, "Platform boundary"): which target a build is for is
decided in three places and nowhere else.

  1. pixelflow-codegen/src/mod.rs                    CPU ISA and GPU codegen
  2. pixelflow-core/src/lattice/                     LatticeBackend
  3. pixelflow-runtime/src/platform/ and
     pixelflow-runtime/src/engine_troupe/launch/     OS drivers

check_cfg_encapsulation.py asks what *shape* a platform cfg has, in any file.
This asks *where* it is: a `cfg(...)`, `cfg_attr(...)` or `cfg!(...)` whose
predicate names a platform (that checker's list, plus `wasi`) in a file
outside the seams fails, whatever its shape and whatever comment sits beside
it. The `// cfg-encapsulation:` opt-out does not apply here; the allow-list
below is the only exception, and it is reviewed as a diff.

`tests/`, `benches/` and `examples/` are not read: a test may ask which
machine it is running on.

`platform_seam_allowlist.txt` lists every cfg that was outside the seams when
this check was written. It only shrinks, held by the same three failures as
the other baselines: a cfg it does not list (`new`), a line that matches
nothing any more (`dead`, dropped by `--update-allowlist`, which never adds
one), and a line the merge base does not have (`grown`, baseline_ratchet.py).
Moving code into a seam removes its lines; nothing adds them.
"""
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import baseline_ratchet as ratchet
import check_cfg_encapsulation as encapsulation

ROOT = Path(__file__).resolve().parent.parent
ALLOWLIST = Path(__file__).resolve().parent / "platform_seam_allowlist.txt"
HEADER = """\
# Platform cfgs outside the three seams of AGENTS.md "Platform boundary", as
# they stood when scripts/check_platform_seams.py was written.
# This list only shrinks. Move the code into a seam, then drop its line with
# `python3 scripts/check_platform_seams.py --update-allowlist`.
# Format: <path>\\t<the line the cfg starts on>
"""

SEAMS = (
    "pixelflow-codegen/src/mod.rs",
    "pixelflow-core/src/lattice/",
    "pixelflow-runtime/src/platform/",
    "pixelflow-runtime/src/engine_troupe/launch/",
)

PLATFORM = re.compile(encapsulation.PLATFORM_PREDICATE.pattern[:-3] + r"|wasi)\b")
CFG = re.compile(r"(?<![A-Za-z0-9_])cfg(_attr)?\s*!?\s*\(")
TEST_PATH = re.compile(r"(^|/)(tests|benches|examples)/")


def in_seam(path):
    return any(path == seam or (seam.endswith("/") and path.startswith(seam)) for seam in SEAMS)


def platform_cfgs(source):
    """Every `(line number, line)` on which a platform cfg starts."""
    lines = source.splitlines()
    masked = encapsulation.mask_comments_and_strings(lines)
    for index, line in enumerate(masked):
        for found in CFG.finditer(line):
            inside, _, _ = encapsulation.collect_balanced_parens(masked, index, found.end() - 1)
            predicate = encapsulation.first_top_level_arg(inside) if found[1] else inside
            if PLATFORM.search(predicate):
                yield index + 1, lines[index].strip()
                break


def tracked_sources(root):
    listed = subprocess.run(
        ["git", "ls-files", "*.rs"], cwd=root, check=True, capture_output=True, text=True
    )
    return [p for p in listed.stdout.splitlines() if (root / p).is_file()]


def main(argv):
    found = {}
    for path in tracked_sources(ROOT):
        if in_seam(path) or TEST_PATH.search(path):
            continue
        for number, line in platform_cfgs((ROOT / path).read_text(encoding="utf-8")):
            found.setdefault(f"{path}\t{line}", []).append(number)
    now = Counter({key: len(numbers) for key, numbers in found.items()})
    allowed = ratchet.entries(ALLOWLIST.read_text(encoding="utf-8")) if ALLOWLIST.exists() else Counter()

    if "--update-allowlist" in argv:
        kept = sorted((now & allowed).elements())
        ALLOWLIST.write_text(HEADER + "".join(f"{key}\n" for key in kept), encoding="utf-8")
        print(f"allow-list: {sum(allowed.values())} -> {len(kept)}")
        allowed = Counter(kept)

    new, dead = now - allowed, allowed - now
    for key in sorted(new):
        path, line = key.split("\t", 1)
        where = ", ".join(f"{path}:{number}" for number in found[key])
        print(f"FAIL [new] {where}: `{line}`")
    for key in sorted(dead.elements()):
        print(f"FAIL [dead] {key}")
    if new:
        print(
            "\nA platform cfg outside the three seams (AGENTS.md, \"Platform boundary\"). "
            "Select the target in a seam and call what it selected from here; a new "
            "platform fork needs a human's explicit authorization, not a line in "
            f"{ALLOWLIST.name}."
        )
    if dead:
        print(
            f"\n{sum(dead.values())} line(s) of {ALLOWLIST.name} match nothing in the tree. "
            "Drop them: python3 scripts/check_platform_seams.py --update-allowlist"
        )
    grown = ratchet.report_growth(ROOT, ALLOWLIST, "\t")
    if new or dead or grown:
        return 1
    files = len({key.split("\t", 1)[0] for key in allowed})
    print(
        f"OK: no platform cfg outside the three seams beyond the allow-list "
        f"({sum(allowed.values())} in {files} files still to move)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
