#!/usr/bin/env python3
"""Hold the compiler's rustdoc to "every link resolves", private items included.

The compiler -- `ir`, `search`, `codegen`, `frontend` -- is `pub(crate)` inside
the `pixelflow` crate, so its documentation is rendered only with
`--document-private-items`, and its intra-doc links are its map. This runs

    cargo doc -p pixelflow --lib --no-deps --document-private-items

and fails on every rustdoc or rustc diagnostic it prints, with one lint
ratcheted instead of denied:

  rustdoc::private_intra_doc_links   a public item's documentation links to a
      private one. The link resolves in the rendering this check builds and is
      dead in the one a user of the crate reads. #1760 made the compiler
      private under documentation that had been written for public crates, and
      left 84 of these. They are listed in rustdoc_private_links_baseline.txt,
      one line an occurrence:

          <path>\t<public item> -> <private item>

      The list only shrinks (baseline_ratchet.py): a link not on it fails as
      `new`, a line that no longer matches fails as `fixed` until it is
      dropped, and a line the merge base does not hold fails as `grown`.

Everything else -- an unresolved link, a redundant explicit target, an invalid
code block, a bare URL -- is a failure with no baseline, as `-D warnings` made
it when this check was a workflow step over `pixelflow-codegen` alone.

The build is the default-feature one, which is what a consumer compiles. A
link to an item that exists only under a feature is unresolved there and is
written as plain code, not as a link.

Usage:
  check_rustdoc_links.py                    run cargo doc and judge it
  check_rustdoc_links.py --update-baseline  drop baseline lines that no longer match
"""
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import baseline_ratchet as ratchet

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "scripts" / "rustdoc_private_links_baseline.txt"
PRIVATE_LINK = "rustdoc::private_intra_doc_links"
PRIVATE_LINK_MESSAGE = re.compile(r"public documentation for `(.+)` links to private item `(.+)`")
CARGO_DOC = [
    "cargo", "doc", "-p", "pixelflow", "--lib", "--no-deps", "--document-private-items",
    "--message-format=json",
]
HEADER = (
    "# Public documentation in `pixelflow` that links to a private item, as of #1760:\n"
    "# path, the public item, the private item it links to. One line an occurrence.\n"
    "# This list only shrinks. Fix one (link something public, or write the name as\n"
    "# plain code), then drop its line with\n"
    "# `python3 scripts/check_rustdoc_links.py --update-baseline`.\n"
)


class UnreadableDiagnostic(Exception):
    """A diagnostic this check cannot place, so cannot judge."""


def classify(lines):
    """`(private links, everything else)` from cargo's JSON message stream.

    Private links are a `Counter` of baseline entries. Everything else is the
    rendered text of each remaining warning or error, in order.
    """
    private, other = Counter(), []
    for line in lines:
        if not line.startswith("{"):
            continue
        record = json.loads(line)
        if record.get("reason") != "compiler-message":
            continue
        message = record["message"]
        if message["level"] not in ("warning", "error"):
            continue
        code = (message.get("code") or {}).get("code")
        if code != PRIVATE_LINK:
            if message["spans"] or code:
                text = message["rendered"] or message["message"]
                if "-->" not in text and message["spans"]:
                    locs = ", ".join(
                        f"{s['file_name']}:{s.get('line_start', '?')}"
                        for s in message["spans"]
                        if s.get("file_name")
                    )
                    if locs:
                        text = f"[{locs}] {text}"
                other.append(text)
            continue
        named = PRIVATE_LINK_MESSAGE.fullmatch(message["message"])
        primary = [span for span in message["spans"] if span["is_primary"]]
        if not named or len(primary) != 1:
            raise UnreadableDiagnostic(message["rendered"] or message["message"])
        private[f"{primary[0]['file_name']}\t{named.group(1)} -> {named.group(2)}"] += 1
    return private, other


def judge(private, other, baseline):
    """The failure lines for one run against one baseline."""
    failures = [f"FAIL [rustdoc] {text.rstrip()}" for text in other]
    for key in sorted((private - baseline).elements()):
        path, link = key.split("\t")
        failures.append(f"FAIL [new] {path}: public documentation for {link} (a private item)")
    for key in sorted((baseline - private).elements()):
        failures.append(f"FAIL [fixed] {key}: drop it from the baseline (--update-baseline)")
    return failures


def main(argv):
    ran = subprocess.run(CARGO_DOC, cwd=ROOT, capture_output=True, text=True)
    try:
        private, other = classify(ran.stdout.splitlines())
    except UnreadableDiagnostic as unreadable:
        print(f"FAIL [unreadable] a private-link diagnostic in a shape this check does not know:\n{unreadable}")
        return 1
    baseline = ratchet.entries(BASELINE.read_text(encoding="utf-8")) if BASELINE.exists() else Counter()

    if "--update-baseline" in argv:
        kept = sorted((private & baseline).elements())
        BASELINE.write_text(HEADER + "".join(f"{key}\n" for key in kept), encoding="utf-8")
        print(f"baseline: {sum(baseline.values())} -> {len(kept)}")
        baseline = Counter(kept)

    failures = judge(private, other, baseline)
    for failure in failures:
        print(failure)
    if ran.returncode != 0 and not failures:
        # cargo failed for a reason that is not a diagnostic: say why, never pass.
        print(f"FAIL [cargo] `{' '.join(CARGO_DOC)}` exited {ran.returncode}:\n{ran.stderr}")
        return 1
    grown = ratchet.report_growth(ROOT, BASELINE, "\t") if BASELINE.exists() else 0
    if failures or grown:
        print("\nThe rules, and what to do instead, are in scripts/check_rustdoc_links.py.")
        return 1
    print(
        f"OK: every doc link in pixelflow resolves, private items included "
        f"({sum(baseline.values())} public-to-private links still to fix)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
