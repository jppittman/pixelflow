"""Read packed_picker CSV, fit training shapes only and score frozen picks."""

import csv
import itertools
import statistics
import sys
from collections import defaultdict

features = "scan traffic updates sums l1 l2 panels".split()
groups = defaultdict(list)
for row in csv.DictReader(sys.stdin):
    key = tuple(row[name] for name in ("split", "m", "k", "n"))
    groups[key].append((tuple(float(row[name]) for name in features),
                        float(row["ns"]), int(row["picked"])))


def ratios(split, weights):
    for key, runs in groups.items():
        if key[0] != split:
            continue
        if weights is None:
            [elapsed] = [ns for _, ns, picked in runs if picked]
        else:
            def score(run):
                return sum(x * y for x, y in zip(weights, run[0]))
            elapsed = min(runs, key=score)[1]
        yield elapsed / min(ns for _, ns, _ in runs)


grid = itertools.product([1, 2, 4, 8, 16, 32], [1], [1, 4, 16, 64, 128],
                         [1, 8, 32, 128, 512], [0, .05, .25, 1],
                         [0, .05, .25, 1], [1, 128, 1024])
fit = min(grid, key=lambda w: statistics.geometric_mean(ratios("train", w)))
print("Training fit", fit)
for name, weights in [("unit", [1] * len(features)), ("compiled", None), ("refit", fit)]:
    for split in ["train", "held"]:
        r = list(ratios(split, weights))
        print(name, split, len(r), "exact", r.count(1), "within 5%",
              sum(x <= 1.05 for x in r), "geomean", round(statistics.geometric_mean(r), 4),
              "worst", round(max(r), 4))
