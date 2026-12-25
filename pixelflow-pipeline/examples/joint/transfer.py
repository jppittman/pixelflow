"""Retest confirmed interactions on distinct training kernels and freeze one pair."""
import csv
import sys
from collections import Counter
from pathlib import Path

from confirm import REPEATS, load
from interactions import stats


def transfer(folder, fit):
    pairs = load(folder / "transfer.jsonl", by_case=True)
    plan = [tuple(line.split("\t")[:3]) for line in
            (folder / "transfer.tsv").read_text().splitlines()]
    if len(plan) != len(pairs) or set(pairs) != {(x, y, case) for case, x, y in plan}:
        raise ValueError("incomplete transfer data")
    measured = {k for k, r in pairs.items() if r["times_fs"]}
    runs = [load(folder / f"other-{i}.jsonl", by_case=True) for i in range(REPEATS)]
    if any(set(run) != measured for run in runs):
        raise ValueError("missing or extra transfer run")
    results = [stats(r, [run[k] for run in runs] if k in measured else [])
               for k, r in sorted(pairs.items())]
    with (folder / "transfer.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in results for k in r)))
        writer.writeheader()
        writer.writerows(results)
    with (folder / "pairs.csv").open() as f:
        candidates = {(r["x"], r["y"]) for r in csv.DictReader(f)
                      if r["stable"] == "True" and float(r["mixed_pct"]) < 0
                      and int(r["wins"]) == REPEATS}
    wins = Counter()
    for r in results:
        key = r["x"], r["y"]
        if key in candidates:
            print(*key, r["case"], r.get("joint_vs_best_pct"), r.get("wins"))
            if r.get("stable") and r["mixed_pct"] < 0 and r["wins"] == REPEATS:
                wins[key] += 1
    print("additional consistent wins", wins)
    if not wins:
        raise ValueError("no pair transfers. Retain stock")
    chosen = min(wins, key=lambda pair: (-wins[pair], pair))
    print("one-pair experimental policy", chosen)
    stock = (fit / "stock.tsv").read_text().splitlines()
    alt = (fit / "proposal-0.tsv").read_text().splitlines()
    with (folder / "pair.tsv").open("x") as f:
        for a, b in zip(stock, alt, strict=True):
            if a.rsplit("\t", 1)[0] != b.rsplit("\t", 1)[0]:
                raise ValueError("misaligned weights")
            print(b if a.split("\t")[0] in chosen else a, file=f)


if __name__ == "__main__":
    transfer(Path(sys.argv[1]), Path(sys.argv[2]))
