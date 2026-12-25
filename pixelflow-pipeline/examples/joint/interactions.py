"""Audit the mixed derivatives, then probe transfer on other training inputs."""
import csv
import json
import random
import sys
from pathlib import Path
from statistics import median
from confirm import REPEATS, discovery, load


def check(r):
    ids = r["classes"]
    parity = [i for i in range(4) if ids.count(i) % 2]
    if parity != r["mixed_identity"]:
        raise ValueError(f"incorrect program parity {r}")
    t = r["times_fs"]
    win = [100 * v < 98 * t[0] for v in t] if t else None
    if win != r["beats_2pct"] or bool(sum(win or []) % 2) != r["mixed_win"]:
        raise ValueError(f"incorrect win parity {r}")
    if t is None:
        if r["contrast_fs"] or any(r["samples_ns"]):
            raise ValueError(f"invalid cancellation {r}")
        return
    a, b, c, d = t
    if a - b - c + d != r["contrast_fs"]:
        raise ValueError(f"incorrect timing contrast {r}")
    for i, samples in enumerate(r["samples_ns"]):
        if len(samples) != r["rounds"]:
            raise ValueError(f"incomplete timing block {r}")
        pool = [int(ns * 1e6 + 0.5) for j, group in enumerate(r["samples_ns"])
                if ids[i] == ids[j] for ns in group]
        if min(pool) <= 0 or int(median(pool)) != t[i]:
            raise ValueError(f"invalid timing median {r}")


def stats(r, repeats):
    check(r)
    out = dict(x=r["x"], y=r["y"], case=r["case"], home=r["home"],
               both=all(map(any, r["hits"])), ids="".join(map(str, r["classes"])),
               parity=bool(r["mixed_identity"]), reach=" ".join(r["mixed_reach"]),
               measured=bool(r["times_fs"]), discovery_fs=r["contrast_fs"],
               win_parity=r["mixed_win"], repeats=len(repeats))
    if not repeats:
        return out
    for a in repeats:
        check(a)
        for k in ("case", "x", "y", "home", "hits", "mixed_reach", "classes", "changed_outputs"):
            if a[k] != r[k]:
                raise ValueError(f"nonreproducible {k} at {out}")
    times = [t["times_fs"] for t in repeats]
    mixed = [100 * t["contrast_fs"] / t["times_fs"][0] for t in repeats]
    joint = [100 * (d / min(a, b, c) - 1) for a, b, c, d in times]
    for tag, column in zip(("00", "10", "01", "11"), zip(*times), strict=True):
        out[f"ns_{tag}"] = median(column) / 1e6
    out.update(mixed_pct=median(mixed), low_pct=min(mixed), high_pct=max(mixed),
               same_sign=sum(v * r["contrast_fs"] > 0 for v in mixed),
               stable=all(v * r["contrast_fs"] > 0 and abs(v) >= 2 for v in mixed),
               joint_vs_best_pct=median(joint), wins=sum(v < -2 for v in joint),
               joint_vs_base_pct=median(100 * (d/a-1) for a, b, c, d in times),
               odd_wins=sum(t["mixed_win"] for t in repeats))
    return out


def report(folder, fit):
    pairs = discovery(folder)
    measured = {k for k, r in pairs.items() if r["times_fs"]}
    runs = [load(folder / f"repeat-{i}.jsonl") for i in range(REPEATS)]
    if any(set(run) != measured for run in runs):
        raise ValueError("missing or extra confirmation pair")
    results = [stats(r, [run[k] for run in runs] if k in measured else [])
               for k, r in sorted(pairs.items())]
    with (folder / "pairs.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in results for k in r)))
        writer.writeheader()
        writer.writerows(results)
    for k in ("both", "reach", "parity", "measured", "win_parity", "stable"):
        print(k, sum(bool(r.get(k)) for r in results))
    census = {"census": {}, "exposure": {}}
    for line in (fit / "trace.jsonl").read_text().splitlines():
        obs = json.loads(line)
        stage = obs["info"]["stage"]
        if stage in census:
            census[stage][obs["case"]] = set(obs["visits"][0])
    jobs = []
    rng = random.Random(309723)
    for r in results:
        if not r.get("stable"):
            continue
        print(r["x"], r["y"], r["case"], round(r["mixed_pct"], 2),
              round(r["joint_vs_best_pct"], 2), r["wins"])
        for case, rows in sorted(census["exposure" if r["home"] else "census"].items()):
            if case != r["case"] and {r["x"], r["y"]} <= rows:
                jobs.append((case, r["x"], r["y"], str(r["home"]).lower(),
                             rng.randrange(1 << 57), 16))
    rng.shuffle(jobs)
    print(len(jobs), "other co-visited training contexts")
    with (folder / "transfer.tsv").open("x") as f:
        for job in jobs:
            print(*job, sep="\t", file=f)


if __name__ == "__main__":
    report(Path(sys.argv[1]), Path(sys.argv[2]))
