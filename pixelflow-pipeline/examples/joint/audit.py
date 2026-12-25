"""Verify terminal credit logs and all row projections without running codegen."""
import json
import math
from collections import defaultdict, Counter
from pathlib import Path
import sys

from decision_registry import prices, schema_for_setup


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(root, destination):
    setup = json.loads((root / "setup.json").read_text())
    schema_for_setup(setup)
    stock = prices(root / "stock.tsv")
    rows = sorted(set(k[0] for k in stock))
    require(sorted(setup["eligible"]) == rows, "schema mismatch")
    training = set(setup["training"])
    validation = set(setup["validation"])
    require(not training.intersection(validation), "split overlap")
    logs = defaultdict(list)
    summaries = {r: Counter() for r in rows}
    hits = Counter()
    timing = Counter()
    with (root / "trace.jsonl").open() as stream:
        for line in stream:
            t = json.loads(line)
            info = t["info"]
            stage = info["stage"]
            require(t["case"] in (validation if stage == "validation" else training), "leakage")
            if stage in {"census", "exposure"}:
                require(t["identical"], "nonrepeatable pair")
                continue
            if stage == "validation" or (stage == "joint" and setup.get("mode") in {"second", "attention"}):
                continue
            require(stage == "gradient", stage)
            epoch, row = info["epoch"], info["row"]
            require(row not in info["mask"], "intervention in context")
            require(set(info["mask"]).issubset(rows), "unknown context")
            logs[epoch, row].append(t)
            stat = summaries[row]
            stat["attempts"] += 1
            seen = [obs.get(row, 0) for obs in t["visits"]]
            require(bool(seen[0]) == bool(seen[1]), f"first reach changed {row}")
            stat["reached"] += int(any(seen))
            stat["visits"] += sum(seen)
            if t["identical"]:
                require(t["gradient_fs"] == t["changed_outputs"] == 0 and
                        t["median_fs"] is None, "false replica credit")
                continue
            require(min(seen) > 0, "unreached row changed the program")
            ns = t["samples_ns"]
            n = setup["rounds"]
            require(all(len(v) == n and min(v) > 0 for v in ns), "missing sample")
            for a, v in enumerate(ns):
                ticks = sorted(math.floor(x * 1e6 + .5) for x in v)
                mid = (ticks[(n-1)//2]+ticks[n//2])//2
                require(abs(mid-t["median_fs"][a]) <= 1, "median disagrees with timing")
            x, y = t["median_fs"]
            require(y-x == t["gradient_fs"], "wrong pullback sign or magnitude")
            stat["distinct"] += 1
            stat["nonzero"] += int(x != y)
            stat["faster"] += int(y < x)
            stat["output_changes"] += int(t["changed_outputs"] > 0)
            hits[t["case"]] += 1
            timing["metal" if t["case"].startswith("metal/") else "cpu"] += 1
    current = stock
    for e in range(setup["epochs"]):
        candidate = prices(root / f"proposal-{e}.tsv")
        step = prices(root / f"epoch-{e}.tsv")
        nxt = prices(root / f"singles-{e}.tsv") if setup.get("mode") in {"second", "attention"} else step
        decisions = json.loads((root / f"decisions-{e}.json").read_text())
        require(stock.keys() == candidate.keys() == step.keys() == nxt.keys(), "mixed schemas")
        require(sorted(d["row"] for d in decisions) == rows, "incomplete projection")
        for d in decisions:
            r = d["row"]
            runs = logs[e, r]
            require(len(runs) == d["attempts"] > 0, r)
            total = sum(t["gradient_fs"] for t in runs)
            mass = sum(t["median_fs"][0] for t in runs if t["median_fs"])
            distinct = sum(not t["identical"] for t in runs)
            wins = sum(t["gradient_fs"] < 0 for t in runs)
            apply = total*100 < -mass and wins*2 > distinct
            require([total, mass, distinct, wins, apply] ==
                    [d[k] for k in ("gradient_sum_fs", "base_fs", "distinct", "wins", "applied")], r)
            keys = [k for k in stock if k[0] == r]
            require(any(candidate[k] != current[k] for k in keys), "null proposal")
            require(all(nxt[k] == (candidate if apply else current)[k] for k in keys), r)
            summaries[r]["updates"] += int(apply)
        current = step
    frozen = prices(root / "frozen.tsv")
    for k in stock:
        summaries[k[0]]["frozen_changes"] += int(stock[k] != frozen[k])
    fields = "attempts reached visits distinct nonzero faster output_changes updates frozen_changes".split()
    with destination.open("x") as f:
        print("row", *fields, sep="\t", file=f)
        for r in rows:
            print(r, *(summaries[r][k] for k in fields), sep="\t", file=f)
    print(f"{len(training)} training cases, {len(validation)} validation, {dict(timing)} distinct pairs")
    for key in fields:
        print(key, sum(s[key] for s in summaries.values()), "across",
              sum(s[key] > 0 for s in summaries.values()), "rows")
    print("No gradient trace", [r for r,s in summaries.items() if not s["reached"]])
    print("Frozen changes", [r for r,s in summaries.items() if s["frozen_changes"]])


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
