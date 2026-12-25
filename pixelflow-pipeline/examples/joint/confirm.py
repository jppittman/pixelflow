"""Retime every possible noncancelling contrast. No timing-based shortlisting."""
import itertools
import json
import random
import sys
from pathlib import Path

from decision_registry import schema_for_rows

REPEATS = 12


def load(path, *, by_case=False):
    pairs = {}
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            pair = (r["x"], r["y"])
            if by_case:
                pair += (r["case"],)
            if pair in pairs or pair[0] >= pair[1]:
                raise ValueError(f"duplicate or out-of-order pair {pair}")
            a, b, c, d = r["classes"]
            cancelled = (a == b and c == d) or (a == c and b == d)
            if cancelled != (r["times_fs"] is None):
                raise ValueError(f"cancellation disagrees with measurement for {pair}")
            pairs[pair] = r
    return pairs


def discovery(folder):
    pairs = load(folder / "scan.jsonl")
    rows = sorted(set(itertools.chain.from_iterable(pairs)))
    schema_for_rows(rows)
    if set(pairs) != set(itertools.combinations(rows, 2)):
        raise ValueError("incomplete pair scan")
    return pairs


def confirm(folder, mode="scan"):
    if mode == "scan":
        pairs, prefix = discovery(folder), "confirm"
    elif mode == "transfer":
        pairs, prefix = load(folder / "transfer.jsonl", by_case=True), "other"
    else:
        raise ValueError("expected scan or transfer")
    rng = random.Random(372971 if mode == "scan" else 482092)
    cases = [r for r in pairs.values() if r["times_fs"] is not None]
    if not cases:
        raise ValueError("no noncancelling comparisons to confirm")
    print(len(cases), "pairs per repetition")
    for i in range(REPEATS):
        rng.shuffle(cases)
        with (folder / f"{prefix}-{i}.tsv").open("x") as out:
            for r in cases:
                print(r["case"], r["x"], r["y"], str(r["home"]).lower(),
                      rng.randrange(1 << 57), 16, sep="\t", file=out)


if __name__ == "__main__":
    confirm(Path(sys.argv[1]), *sys.argv[2:])
