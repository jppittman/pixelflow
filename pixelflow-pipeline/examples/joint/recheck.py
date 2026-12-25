"""Independent remeasurement of every confirmed edge on its discovery inputs.

Include guard placement and eviction at every co-visited training case as a
fixed diagnostic. Do not modify training decisions based on these repeats.
"""
from collections import defaultdict
import csv
import json
from pathlib import Path
import random
from statistics import median
import subprocess
import sys

from audit import require
from mixed_audit import cross

REPETITIONS = 12
GUARD = ("allocation.evict", "guards.together")


def recheck(binary, fit, dest):
    dest.mkdir()
    rng = random.Random(29234)
    setup = json.loads((fit / "setup.json").read_text())
    seen = {}
    with (fit / "trace.jsonl").open() as f:
        for line in f:
            t = json.loads(line)
            if t["info"]["stage"] == "census":
                seen[t["case"]] = set(t["visits"][0])
    require(set(seen) == set(setup["training"]), "incomplete training census")
    summaries = []
    for epoch in range(setup["epochs"]):
        start = fit / (f"epoch-{epoch-1}.tsv" if epoch else "stock.tsv")
        alt = fit / f"proposal-{epoch}.tsv"
        votes = defaultdict(list)
        with (fit / f"mixed-{epoch}.jsonl").open() as f:
            for line in f:
                q = json.loads(line)
                key = q["x"], q["y"], q["case"], q["home"]
                votes[key].append(q["credit_ppm"] or 0)
        targets = {k for k, values in votes.items() if median(values) > 0}
        targets.update((*GUARD, case, False) for case in seen if set(GUARD) <= seen[case])
        require(targets, "empty diagnostic")
        data = defaultdict(list)
        for rep in range(REPETITIONS):
            plan = dest / f"plan-{epoch}-{rep}.tsv"
            output = dest / f"data-{epoch}-{rep}.jsonl"
            jobs = sorted(targets)
            rng.shuffle(jobs)
            with plan.open("x") as f:
                for x, y, case, home in jobs:
                    require(case in seen, "non-training input")
                    print(case, x, y, str(home).lower(), rng.randrange(1 << 57),
                          24, sep="\t", file=f)
            # A worker can calibrate on a different core before it gets to
            # the first sample. Discard that complete process, keeping its
            # records for inspection. All other failures propagate at once.
            for attempt in range(3):
                result = subprocess.run([binary, "mixed-at", start, alt, plan, output],
                                        stderr=subprocess.PIPE, text=True)
                sys.stderr.write(result.stderr)
                if result.returncode == 0:
                    break
                if "unstable intervention clock after 8 attempts" not in result.stderr or attempt == 2:
                    result.check_returncode()
                rejected = dest / f"rejected-{epoch}-{rep}-{attempt}.jsonl"
                output.rename(rejected)
                print("Discarded unstable worker", rejected, file=sys.stderr, flush=True)
            observations = list(map(json.loads, output.read_text().splitlines()))
            for key, q in zip(jobs, observations, strict=True):
                require((q["x"], q["y"], q["case"], q["home"]) == key, "wrong replay job")
                data[key].append(q)
        for (x, y, case, home), replicates in sorted(data.items()):
            require(len(replicates) == REPETITIONS, "incomplete replication")
            require(len({tuple(r["classes"]) for r in replicates}) == 1, "unstable code grouping")
            times = [r["times_fs"] for r in replicates]
            odd = [r["mixed_win"] for r in replicates]
            row = dict(epoch=epoch, x=x, y=y, case=case, home=home, cross=cross((x, y)),
                       ids="".join(map(str, replicates[0]["classes"])), measured=bool(times[0]),
                       odd=sum(odd), repeats=REPETITIONS, qualified=0)
            if times[0]:
                effects = [100*(a-b-c+d)/a for a,b,c,d in times]
                gains = [100*(d/min(a,b,c)-1) for a,b,c,d in times]
                row.update(mixed_pct=median(effects), joint_vs_best_pct=median(gains),
                           negative=sum(v < 0 for v in effects), wins=sum(v < 0 for v in gains),
                           qualified=sum(x and y < -2 and z < -2 for x,y,z in zip(odd,effects,gains)))
            summaries.append(row)
    with (dest / "recheck.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for s in summaries for k in s)))
        writer.writeheader()
        writer.writerows(summaries)


if __name__ == "__main__":
    recheck(*(Path(s).resolve() for s in sys.argv[1:]))
