"""Replay a four-corner measurement of the two bias flips in an accepted edit."""
from collections import Counter
from itertools import permutations
import json
from pathlib import Path
from statistics import median, geometric_mean
import sys

from attention_audit import edits
from compare import FILES, digest, require, require_stop


def read(path):
    return json.loads(path.read_text())


def audit(primary, folder):
    trace = [json.loads(v) for v in (primary / "paired.jsonl").read_text().splitlines()]
    endpoints = {int(v["learned"]["index"]): v["learned"] for v in trace}
    require(set(endpoints) == set(range(12)), "endpoint coverage")
    full = read(primary / "prices.tsv")
    data = read(folder / "summary.json")
    x, y = data["rows"]
    require(len(data["shaders"]) == 12 and x != y, "ablation shape")
    for m in range(4):
        policy = read(primary / "prices.tsv")
        for i, row in enumerate((x, y)):
            require(policy["columns"][row]["bias"], "absent update")
            policy["columns"][row]["bias"] = bool(m & (1 << i))
        require(policy == read(folder / f"{m}.tsv"), "changed unrelated weight")
    qualified, changing, totals = [], [], [[], [], [], []]
    for idx, summary in enumerate(data["shaders"]):
        endpoint = endpoints[idx]
        require(endpoint["name"] == summary["name"], "misaligned summary")
        programs, edges, ratios = {}, Counter(), []
        for b in range(8):
            times, order = [], []
            for m in range(4):
                root = folder / f"{idx}-{b}-{m}"
                t = read(root / "run.json")
                require(t["extent"] == [64, 64] and t["limits"] == endpoint["limits"],
                        "incorrect limits")
                require_stop(t["stop"])
                choices = set(endpoint["choices"]) ^ {r for i, r in enumerate((x, y))
                                                       if not m & (1 << i)}
                require(set(t["choices"]) == choices, "changed wrong row")
                expected = {(r, c): d for r, c, v, d in full["values"] if r in choices and v != d}
                require(expected == edits(t), "incorrect installed coefficients")
                h = {k: digest(root/k) for k in FILES}
                require(h == t["hashes"] == programs.setdefault(m, h), "unstable program")
                require(all(h[k] == endpoint["sha256"][k] for k in ["source", "uniforms"]),
                        "input changed")
                require(m != 3 or h == endpoint["sha256"], "changed endpoint")
                require(len(t["samples_ns"]) == 31 and t["reps"] == 32, "timing count")
                times.append(median(t["samples_ns"])/(32*4096))
                require(t["ns"] == times[-1] > 0, "timing mismatch")
                order.append((t["position"], m))
            ordered = [m for _, m in sorted(order)]
            require(sorted(p for p, _ in order) == list(range(4)), "arm positions")
            edges.update(zip(ordered, ordered[1:]))
            ids = [programs[m]["image"] for m in range(4)]
            pooled = [median(t for t, j in zip(times, ids) if j == i) for i in ids]
            ratios.append([v/pooled[0] for v in pooled])
        require(edges == Counter({p: 2 for p in permutations(range(4), 2)}), "unbalanced orders")
        r = [median(column) for column in zip(*ratios)]
        require(summary["ratios"] == r, "bad aggregate")
        for j, ratio in enumerate(r):
            totals[j].append(ratio)
        if len(set(ids)) > 1:
            changing.append(endpoint["name"])
        if sum(v[3] < .98 * min(v[:3]) for v in ratios) >= 5:
            qualified.append(endpoint["name"])
    aggregate = [geometric_mean(t) for t in totals]
    require(aggregate == data["aggregate"], "aggregate mismatch")
    return dict(rows=[x, y], ratios=aggregate, changed=changing, joint_wins=qualified)


if __name__ == "__main__":
    print(json.dumps(audit(*map(Path, sys.argv[1:])), indent=2))
